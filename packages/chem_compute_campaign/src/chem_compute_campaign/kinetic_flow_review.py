"""Read-only comparison of supplied molar flows across one reactor boundary."""

import csv
import io
import math
from itertools import pairwise
from statistics import mean, stdev
from typing import Annotated, Literal

from pydantic import Field, field_validator
from scipy.constants import physical_constants

from .free_energy_checks import formula_counts
from .kinetic_handoff import Input, Name, integrate_samples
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


class CurrentTrace(Input):
    """Batch or flow CSV: condition_id,boundary,time_s,current,current_unit,charge_source. Total current only."""

    path: Name = Field(pattern=r"\.[cC][sS][vV]$")
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    polarity: Literal["negative", "positive"]
    alignment_source: Name = Field(description="Evidence for common electrode, direction and time origin.")


class CumulativeNet(Input):
    """两张 CSV 表头 (batch_net_amounts, split_sample_s=all):

    condition_id,boundary,species,time_s,cumulative_net_amount,unit,potential_v,potential_scale,collection_start_s,collection_end_s
    condition_id,boundary,time_s,current,current_unit,charge_source

    第一表每行重复同一全程起止秒数。累计净生成量从明确的零基准起算: 扣除初始及补入量,
    先前取走量只计一次。不是浓度、每次取样量或累计 FE。缺测留空。
    第二表为同电极同一时钟的带符号总电流 (A/mA/uA), 含所有取样时刻及首尾, 不用电流密度或截图估读。
    请给出修正依据、时钟对齐依据、电流方向、产物电子数及来源。
    """

    basis: Literal["sampling_corrected_net_generation"]
    correction_source: Name = Field(description="Evidence that initial and added product are excluded and prior "
                                   "withdrawals already counted once. Not concentration or aliquot amount.")


class FlowTable(Input):
    """One condition in project CSV: condition_id,temperature_k,boundary,species,formula,inlet,outlet,unit
    and optional internal_standard (species name repeated across the condition). With outlet_reconstruction use
    outlet_mole_fraction in place of outlet and include internal_standard.
    """

    path: Name = Field(pattern=r"\.[cC][sS][vV]$")
    condition_id: Name | None = Field(default=None, description="Required unless listing batch candidates.")
    cumulative_net: CumulativeNet | None = None
    liquid_inventory: Literal["initial_sample_refill_final", "final_after_sample"] | None = Field(
        default=None, description="Batch umol: replace net_amount,unit with event,time_s,volume_mL,concentration_mM. "
        "Use initial_sample_refill_final for pre-sampling final stock (transfers strictly inside the window). "
        "Only final_after_sample requires one sample at end time immediately before final residual stock.")
    split_sample_s: float | Literal["all"] | None = Field(
        default=None, description="One liquid inventory with current_trace: compare windows before and after an "
        "interior sample time (s), or 'all' for adjacent windows at every interior sample. Each cut must be "
        "recorded on both tables. Boundary sample and refill count in the later window.")
    sample_plot_species: Name | None = Field(
        default=None, description="With split_sample_s='all', return two editable ScientificPlot documents for "
        "one listed product: signed net rate and Faradaic efficiency across the same run.")
    current_trace: CurrentTrace | None = Field(
        default=None, description="With charge_from=flow_table, replaces the four charge columns, not collection times.")
    operation: Literal["list_conditions"] | None = Field(
        default=None, description="Batch only: omit condition_id, faradaic and batch_replicates to inspect candidates.")
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


class ElectrodeArea(Input):
    """Measured, constant area of the electrode carrying the reported total current."""

    cm2: float = Field(gt=0)
    basis: Name = Field(description="Normalization convention, e.g. geometric or electrochemically active.")
    source: Name


class FaradaicBasis(Input):
    electrode_area: ElectrodeArea | None = None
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


class ChargeRecord(Input):
    """Single electrode, direction and boundary. Both windows are [start, end] in s from the same origin."""

    collection_window_s: list[float] = Field(min_length=2, max_length=2)
    charge_window_s: list[float] = Field(min_length=2, max_length=2)
    absolute_charge_c: float = Field(ge=0, description="Magnitude of integrated charge in coulombs, not current.")
    charge_source: Name

    def issue(self):
        start, end = self.collection_window_s
        if self.collection_window_s != self.charge_window_s or not math.isfinite(end - start) or end <= start:
            return "matching_positive_collection_and_charge_window_required"
        if not self.absolute_charge_c:
            return "zero_charge"
        return None


class FaradaicReview(FaradaicBasis, ChargeRecord):
    net_amounts_mol: dict[Name, float] | None = None
    condition_id: Name | None = Field(default=None, description="Repeat the selected condition for a flow_table.")

    @field_validator("net_amounts_mol", mode="before")
    @classmethod
    def distinct_products(cls, value):
        return Input.distinct_kinetic_keys(value)


class BatchReplicates(Input):
    """Explicit independent runs in the same file, in addition to the selected batch.
    Supply faradaic.electrode_area only if its value, basis and evidence apply to every run.
    """

    additional_condition_ids: list[Name] = Field(min_length=1)
    evidence: Name = Field(description="Independent electrolyses, matching protocol, temperature, pH and feed.")


class FlowReview(Input):
    """Same boundary, interval and molar unit for all species. No inventory correction."""

    model: Literal["flow_review"]
    mode: Literal["flow", "batch_net_amounts"] = "flow"
    batch_replicates: BatchReplicates | None = None
    source: Name
    boundary: Name
    unit: Name = Field(pattern=r"^(kmol|mol|mmol|umol|µmol|μmol|nmol)(/(s|min|h))?$")
    reactant: Name | None = Field(default=None, description="Carbon-containing reference reactant for flow only")
    products: list[Name] = Field(min_length=1, description="Listed products for normalization")
    species: dict[Name, Flow | FractionFlow] | None = Field(default=None, min_length=2)
    outlet_reconstruction: OutletReconstruction | None = None
    faradaic: FaradaicReview | TableCharge | None = None
    flow_table: FlowTable | None = Field(default=None, description="Instead of species; pin SHA256 across conditions.")


def _trace_rows(trace, read, keys):
    sheet = read(trace.path)
    if trace.sha256 and trace.sha256 != sheet["hash"]:
        raise ValueError("current_trace_sha256_mismatch")
    reader = csv.DictReader(io.StringIO(sheet["content"].removeprefix("\ufeff"), newline=""), strict=True)
    headers = reader.fieldnames or []
    if len(headers) != 6 or set(headers) != {
        "condition_id", "boundary", "time_s", "current", "current_unit", "charge_source",
    }:
        raise ValueError("expected_current_trace_headers")
    traces = {k: [] for k in keys}
    for row in reader:
        if None in row or None in row.values() or not row["condition_id"].strip():
            raise ValueError("invalid_current_trace_row")
        key = row["condition_id"].strip()
        if key in traces:
            traces[key].append(row)
    return sheet["hash"], traces


def _trace_integrator(request, key, traces):
    digest, grouped = traces
    trace = request.flow_table.current_trace
    samples = grouped[key]
    units = {"A": 1., "mA": 1e-3, "uA": 1e-6, "µA": 1e-6, "μA": 1e-6}
    labels = {(r["boundary"].strip(), r["current_unit"].strip(), r["charge_source"].strip()) for r in samples}
    if len(labels) != 1:
        raise ValueError("missing_or_mixed_current_trace")
    boundary, unit, ref = labels.pop()
    if boundary != request.boundary or unit not in units or not ref:
        raise ValueError("current_trace_boundary_unit_or_source_invalid")
    times = [float(r["time_s"]) for r in samples]
    if not all(map(math.isfinite, times)) or any(b <= a for a, b in pairwise(times)):
        raise ValueError("current_times_must_increase")
    positions = {t: i for i, t in enumerate(times)}

    def charge(start, end):
        if start >= end or start not in positions or end not in positions:
            raise ValueError("recorded_current_window_endpoints_required")
        window = slice(positions[start], positions[end] + 1)
        currents = [float(r["current"]) * units[unit] for r in samples[window]]
        sign = 1 if trace.polarity == "positive" else -1
        if any(not math.isfinite(v) or sign * v < 0 for v in currents):
            raise ValueError("current_not_finite_or_not_declared_single_polarity")
        gaps = [b - a for a, b in pairwise(times[window])]
        try:
            signed = integrate_samples(currents, gaps)
        except OverflowError as exc:
            raise ValueError("current_integral_out_of_range") from exc
        if not math.isfinite(signed):
            raise ValueError("current_integral_out_of_range")
        meta = dict(trace.model_dump(), sha256=digest, signed_charge_c=signed, current_unit=unit,
                    formula="trapezoid", sample_count=len(currents), max_sample_gap_s=max(gaps),
                    integration_error="not_estimated")
        return dict(charge_start_s=start, charge_end_s=end, absolute_charge_c=sign * signed, charge_source=ref), meta

    return charge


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
    if table.liquid_inventory:
        if not batch or request.unit != "umol":
            raise ValueError("liquid_inventory_requires_batch_umol")
        required = {"condition_id", "boundary", "species", "event", "time_s", "volume_mL", "concentration_mM"}
    elif batch:
        required = {"condition_id", "boundary", "species", "net_amount", "unit"}
        if table.cumulative_net:
            required = (required - {"net_amount"}) | {"time_s", "cumulative_net_amount"}
    elif recon:
        required = (required - {"outlet"}) | {"outlet_mole_fraction", "internal_standard"}
    elif "internal_standard" in headers:
        required.add("internal_standard")
    cfg = request.faradaic
    from_sheet = request.flow_table.operation == "list_conditions" or isinstance(cfg, TableCharge)
    if from_sheet:
        required.update({"potential_v", "potential_scale", "collection_start_s", "collection_end_s"})
        if not table.current_trace:
            required.update({"charge_start_s", "charge_end_s", "absolute_charge_c", "charge_source"})
        if not batch and cfg.amount_basis == "net_amounts_mol":
            required.add("net_amount_mol")
    if len(set(headers)) != len(headers) or set(headers) != required:
        raise ValueError("expected_flow_table_headers")
    ids = [] if table.operation else [table.condition_id]
    if request.batch_replicates:
        ids.extend(request.batch_replicates.additional_condition_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_batch_condition_id")
    grouped = {key: [] for key in ids}
    for i, row in enumerate(reader, 1):
        if None in row or None in row.values() or not row["condition_id"].strip():
            raise ValueError(f"invalid_flow_row:{i}")
        key = row["condition_id"].strip()
        if table.operation or key in grouped:
            grouped.setdefault(key, []).append((i, row))
    traces = _trace_rows(table.current_trace, read, grouped) if table.current_trace else None
    if table.operation:
        return _batch_candidates(request, sheet["hash"], grouped, traces)
    return {key: _condition_rows(request, sheet["hash"], key, rows, traces) for key, rows in grouped.items()}


def _batch_candidates(request, digest, grouped, traces):
    """Keep CSV order and conflicting records; an equal potential does not imply replication."""
    candidates, sources = [], {}
    for key, rows in grouped.items():
        readings = traces[1][key] if traces else [row for _, row in rows]
        for ref in {row["charge_source"].strip() for row in readings} - {""}:
            sources.setdefault(ref, []).append(key)
        try:
            _, source, _ = _condition_rows(request, digest, key, rows, traces)
        except ValueError as exc:
            source = dict(condition_id=key, records=[i for i, _ in rows], issue=str(exc)[:240])
        candidates.append(source)
    return dict(
        type="batch_condition_inventory", solver_invocations=0, path=request.flow_table.path, sha256=digest,
        source=request.source, boundary=request.boundary, unit=request.unit, products=request.products,
        conditions=candidates, duplicate_charge_sources={k: ids for k, ids in sources.items() if len(ids) > 1},
        scope="candidate_ids_only_no_independence_or_condition_equivalence_inferred",
    )


def _known_sum(values):
    """An unmeasured stock or transfer is not a zero contribution."""
    return None if None in values else math.fsum(values)


def _liquid_amounts(rows, mode, split):
    """Require a complete transfer schedule; only adjacent review can isolate blank assays."""
    fields = {"species", "event", "time_s", "volume_mL", "concentration_mM"}
    common = {k: v.strip() for k, v in rows[0][1].items() if k not in fields}
    start, end = float(common["collection_start_s"]), float(common["collection_end_s"])
    if not math.isfinite(end - start) or end <= start:
        raise ValueError("invalid_liquid_window")
    series = {}
    for i, row in rows:
        if any(row[k].strip() != value for k, value in common.items()):
            raise ValueError(f"mixed_liquid_inventory_metadata:{i}")
        event, name = row["event"].strip(), row["species"].strip()
        try:
            t, volume = float(row["time_s"]), float(row["volume_mL"])
            assay = row["concentration_mM"].strip()
            concentration = None if split == "all" and not assay else float(assay)
        except ValueError as exc:
            raise ValueError(f"missing_or_invalid_liquid_measurement:{i}") from exc
        if not math.isfinite(t) or not math.isfinite(volume) or volume <= 0 or (
                concentration is not None and (concentration < 0 or not math.isfinite(volume * concentration))):
            raise ValueError(f"invalid_liquid_measurement:{i}")
        series.setdefault(name, []).append((t, event, volume, concentration, i))

    result, schedule, parts = [], None, {}
    for name, events in series.items():
        if events[0][:2] != (start, "initial") or events[-1][:2] != (end, "final"):
            raise ValueError("liquid_inventory_requires_initial_and_final_at_window_bounds")
        timeline = [entry[:3] for entry in events]
        if schedule is not None and timeline != schedule:
            raise ValueError("inconsistent_liquid_events_across_species")
        schedule = timeline
        volume = events[0][2]
        terms = [None if events[0][3] is None else -volume * events[0][3]]
        cuts = []
        if mode == "final_after_sample":
            if events[-2][:2] != (end, "sample"):
                raise ValueError("terminal_sample_required_before_residual_stock")
            if None not in (events[-2][3], events[-1][3]) and events[-2][3] != events[-1][3]:
                raise ValueError("terminal_sample_and_residual_concentration_mismatch")
        for previous, (t, event, transfer, concentration, i) in pairwise(events[:-1]):
            terminal = mode == "final_after_sample" and i == events[-2][-1]
            if (event not in {"sample", "refill"} or (not terminal and not start < t < end) or t < previous[0]
                    or (t == previous[0] and (previous[1], event) != ("sample", "refill"))):
                raise ValueError(f"invalid_or_duplicate_liquid_event:{i}")
            if split in ("all", t) and event == "sample" and start < t < end:
                # Well-mixed inventory immediately BEFORE withdrawal, not the withdrawn amount.
                cuts.append((len(terms), None if concentration is None else volume * concentration, i, t))
            sign = 1 if event == "sample" else -1
            volume -= sign * transfer
            if volume <= 0 or not math.isfinite(volume):
                raise ValueError(f"invalid_remaining_liquid_volume:{i}")
            terms.append(None if concentration is None else sign * transfer * concentration)
        if not math.isclose(volume, events[-1][2], rel_tol=1e-12):
            raise ValueError("unexplained_liquid_volume_change")
        try:
            terms.append(None if events[-1][3] is None else events[-1][2] * events[-1][3])
            net = _known_sum(terms)
            if split is not None:
                if not cuts:
                    raise ValueError("split_requires_recorded_interior_liquid_sample")
                cuts.append((len(terms) - 1, terms[-1], events[-1][-1], end))
                begin, initial = 1, None if terms[0] is None else -terms[0]
                parts[name] = []
                for index, stock, record, time in cuts:
                    if stock is not None and not math.isfinite(stock):
                        raise ValueError("liquid_inventory_out_of_range")
                    transfers = terms[begin:index]
                    sampled = _known_sum([terms[j] for j in range(begin, index) if events[j][1] == "sample"])
                    refilled = _known_sum([terms[j] for j in range(begin, index) if events[j][1] == "refill"])
                    parts[name].append(dict(end_s=time, end_record=record, initial=initial, final=stock,
                                            sampled=sampled, refilled=None if refilled is None else abs(refilled),
                                            net=None if initial is None else _known_sum([-initial, *transfers, stock])))
                    begin, initial = index, stock
        except OverflowError as exc:
            raise ValueError("liquid_inventory_out_of_range") from exc
        result.append((events[0][-1], dict(common, species=name, net_amount="" if net is None else str(net), unit="umol")))
    return result, parts


def _cumulative_amounts(rows):
    """Difference corrected cumulative net production, never stock or withdrawn samples."""
    fields = {"species", "time_s", "cumulative_net_amount"}
    common = {k: v.strip() for k, v in rows[0][1].items() if k not in fields}
    start, end = float(common["collection_start_s"]), float(common["collection_end_s"])
    series = {}
    for i, row in rows:
        if any(row[k].strip() != value for k, value in common.items()):
            raise ValueError(f"mixed_cumulative_amount_metadata:{i}")
        time = float(row["time_s"])
        raw = row["cumulative_net_amount"].strip()
        value = float(raw) if raw else None
        if not math.isfinite(time) or (value is not None and not math.isfinite(value)):
            raise ValueError(f"invalid_cumulative_amount_record:{i}")
        series.setdefault(row["species"].strip(), []).append((time, value, i))

    result, schedule, parts = [], None, {}
    for name, points in series.items():
        times = [t for t, _, _ in points]
        if (len(times) < 2 or times[0] != start or times[-1] != end or points[0][1] != 0
                or any(b <= a for a, b in pairwise(times))):
            raise ValueError("cumulative_net_requires_zero_at_start_increasing_times_and_final_record")
        if schedule is not None and schedule != times:
            raise ValueError("cumulative_net_requires_common_times_use_blank_for_missing")
        schedule = times
        parts[name] = []
        for (_, initial, first), (time, final, last) in pairwise(points):
            net = None if initial is None or final is None else final - initial
            if net is not None and not math.isfinite(net):
                raise ValueError("cumulative_net_difference_out_of_range")
            parts[name].append(dict(start_record=first, end_record=last, end_s=time,
                                    initial=initial, final=final, net=net))
        total = points[-1][1]
        result.append((points[-1][2], dict(common, species=name, net_amount="" if total is None else str(total))))
    return result, parts


def _condition_rows(request, digest, key, rows, traces):
    if not rows:
        raise ValueError(f"missing_flow_condition:{key}")
    batch = request.mode == "batch_net_amounts"
    recon, cfg = request.outlet_reconstruction, request.faradaic
    from_sheet = request.flow_table.operation == "list_conditions" or isinstance(cfg, TableCharge)
    if request.flow_table.liquid_inventory:
        original_records = [i for i, _ in rows]
        missing_assays = [i for i, row in rows if not row["concentration_mM"].strip()]
        rows, parts = _liquid_amounts(rows, request.flow_table.liquid_inventory, request.flow_table.split_sample_s)
        net_rows = [row for _, row in rows]
    elif request.flow_table.cumulative_net:
        original_records = [i for i, _ in rows]
        rows, parts = _cumulative_amounts(rows)
    if traces:
        start, end = (float(rows[0][1][k]) for k in ("collection_start_s", "collection_end_s"))
        integrate = _trace_integrator(request, key, traces)
        charge, meta = integrate(start, end)
        rows = [(i, dict(row, **charge)) for i, row in rows]
    readings, amounts = set(), {}
    flows, records, conditions, seen = {}, [], set(), set()
    for i, row in rows:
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
    source = dict(path=request.flow_table.path, sha256=digest, condition_id=key, records=records)
    if request.flow_table.cumulative_net:
        source.update(records=original_records, cumulative_net=request.flow_table.cumulative_net.model_dump())
    if request.flow_table.liquid_inventory:
        if missing_assays:
            source["missing_concentration_records"] = missing_assays
        source.update(records=original_records, net_amount_rows=net_rows, liquid_inventory=request.flow_table.liquid_inventory,
                      amount_basis="final_minus_initial_plus_samples_minus_refills_recorded_liquid_only")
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
        if traces:
            source.update(charge_from="current_trace", current_trace=meta)
        charge_data = dict(collection_window_s=[start, end], charge_window_s=[q_start, q_end],
                           absolute_charge_c=charge, charge_source=ref)
        if request.flow_table.operation:
            record = ChargeRecord(**charge_data)
            if not all(map(math.isfinite, amounts.values())):
                raise ValueError("nonfinite_batch_net_amount")
            source.update(**charge_data, issue=record.issue(),
                          missing_products=[k for k in request.products if k not in amounts])
        else:
            cfg = FaradaicReview(**cfg.model_dump(exclude={"charge_from"}), condition_id=key,
                                 **charge_data, net_amounts_mol=amounts or None)
            if request.flow_table.split_sample_s is not None:
                source["sample_intervals"] = _sample_intervals(request, source, cfg, parts, integrate)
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


def _mean_current(cfg, duration, charge, gap):
    """Divide by the common measured duration, never by an instantaneous current sample."""
    total = cfg.absolute_charge_c / duration
    partial = {name: q / duration for name, q in charge.items() if q >= 0}
    if not all(map(math.isfinite, [total, gap / duration, *partial.values()])):
        return dict(status="unavailable", reason="current_out_of_range")
    result = dict(duration_s=duration, total_magnitude_a=total, partial_magnitude_a=partial,
                  signed_charge_gap_per_s_a=gap / duration,
                  scope="window_mean_product_equivalents_only_not_instantaneous_or_pathway_currents")
    area = cfg.electrode_area
    if area is None:
        return dict(result, density_unavailable="electrode_area_and_basis_required")
    density = {name: value / area.cm2 for name, value in partial.items()}
    if not all(map(math.isfinite, [total / area.cm2, *density.values()])):
        return dict(result, density_unavailable="density_out_of_range")
    return dict(result, electrode_area=area.model_dump(), total_magnitude_a_per_cm2=total / area.cm2,
                partial_magnitude_a_per_cm2=density)


def _faradaic(request, rows, table, cfg):
    source = cfg.model_dump(exclude_none=True)

    def unavailable(reason):
        return dict(status="unavailable", reason=reason, source=source)

    start, end = cfg.collection_window_s
    duration = end - start
    if issue := cfg.issue():
        return unavailable(issue)
    if table and cfg.condition_id != table["condition_id"]:
        return unavailable("matching_flow_table_condition_required")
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
    rates = {}
    if request.mode == "batch_net_amounts":
        # Signed inventory change over this collection window, not a steady or area-specific rate.
        means = {k: n / duration for k, n in amounts.items()}
        if all(map(math.isfinite, means.values())):
            rates["window_mean_net_rates_mol_s"] = means
        else:
            warnings.append("window_mean_net_rates_out_of_range")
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
        signed_fractions=signed, net_consumed_products=negative, **rates,
        efficiency_fractions={k: None if k in negative else v for k, v in signed.items()},
        signed_fraction_sum=total, charge_minus_signed_products_c=gap,
        window_mean_current=_mean_current(cfg, duration, charge, gap),
        scope="listed_products_only_no_renormalization_or_mechanism_assignment",
    )


def _sample_intervals(request, table, cfg, parts, integrate):
    """Reuse the same CSV snapshots, clock, signed net inventory and per-window FE review."""
    split = request.flow_table.split_sample_s
    result = dict(split_sample_s=split, boundary_basis="before_sample",
                  missing_products=[k for k in request.products if k not in parts],
                  scope="same_run_recorded_liquid_only_not_independent_replicates")
    a = cfg.collection_window_s[0]
    corrected = request.flow_table.cumulative_net
    if corrected:
        result.update(boundary_basis=corrected.basis, scope="same_run_not_independent_replicates", unit=request.unit)
    windows, cumulative, signed = [], dict.fromkeys(request.products, 0.), 0.
    for i, segment in enumerate(next(iter(parts.values()))):
        b = segment["end_s"]
        charge, trace = integrate(a, b)
        amounts = {k: parts[k][i]["net"] * MOL[request.unit] for k in request.products
                   if k in parts and parts[k][i]["net"] is not None}
        window = cfg.model_copy(update=dict(collection_window_s=[a, b], charge_window_s=[a, b],
                                            absolute_charge_c=charge["absolute_charge_c"], net_amounts_mol=amounts))
        review = _faradaic(request, {}, table, window)
        rates = {k: n / (b - a) for k, n in amounts.items()}
        if not all(map(math.isfinite, rates.values())):
            raise ValueError("window_mean_net_rates_out_of_range")
        row = dict(window_s=[a, b], signed_charge_c=trace["signed_charge_c"],
                   net_amounts_mol=amounts, window_mean_net_rates_mol_s=rates,
                   window_mean_current=review.get("window_mean_current"),
                   charge_minus_signed_products_c=review.get("charge_minus_signed_products_c"),
                   efficiency_fractions=review.get("efficiency_fractions", {}),
                   warnings=review.get("warnings", []), unavailable=review.get("reason"))
        if split == "all":
            signed += trace["signed_charge_c"]
            # A later known stock can restart an interval, not the cumulative balance.
            cumulative = {k: cumulative[k] + value for k, value in amounts.items() if k in cumulative}
            row["missing_products"] = [k for k in request.products if k not in amounts]
            readings = {k: rows[i] for k, rows in parts.items()}
            row.update(cumulative_signed_charge_c=signed, cumulative_net_amounts_mol=cumulative)
            if corrected:
                # A later cumulative observation can be known even if adjacent differences are not.
                row.update(cumulative_readings=readings, cumulative_net_amounts_mol={
                    k: readings[k]["final"] * MOL[request.unit] for k in request.products
                    if k in readings and readings[k]["final"] is not None})
            else:
                row["inventory_umol"] = readings
        windows.append(row)
        a = b
    if split == "all":
        if corrected:
            result.update(sum_of_intervals_mol=cumulative,
                          signed_charge_residual_c=signed - table["current_trace"]["signed_charge_c"],
                          amount_residual_mol={k: v - cfg.net_amounts_mol[k] for k, v in cumulative.items()})
        return dict(result, windows=windows)
    result["early"], result["late"] = windows
    result["inventory_umol"] = {
        k: dict(sample_record=left["end_record"], stock_before_sample_umol=left["final"],
                early=left["net"], late=right["net"]) for k, (left, right) in parts.items()}
    delta = result["late_minus_early"] = {}
    for metric in ("signed_charge_c", "charge_minus_signed_products_c"):
        first, last = result["early"][metric], result["late"][metric]
        delta[metric] = last - first if None not in (first, last) else None
    for metric in ("net_amounts_mol", "window_mean_net_rates_mol_s", "efficiency_fractions"):
        left, right = (result[label][metric] for label in ("early", "late"))
        delta[metric] = {k: right[k] - left[k] if left.get(k) is not None and right.get(k) is not None else None
                         for k in request.products}
    return result


def _sample_plots(request, table, cfg, name):
    """Disconnected interval means, sharing one clock and one liquid inventory."""
    from chem_compute_core.scientific_plot import (
        PlotAxis,
        PlotDataset,
        PlotPoint,
        PlotSource,
        ScientificPlot,
    )

    from .kinetics_inference_forward import digest

    series = table["sample_intervals"]
    context = {k: v for k, v in table.items() if k not in ("sample_intervals", "net_amount_rows")}
    context.update(boundary=request.boundary, source=request.source, species=name, scope=series["scope"],
                   boundary_basis=series["boundary_basis"], faradaic=cfg.model_dump(mode="json", exclude_none=True))
    token = digest(context)
    plots = {}
    for key, metric, label, unit, scale in (
        ("net_rate", "window_mean_net_rates_mol_s", "Window mean net rate", "nmol/s", 1e9),
        ("fe", "efficiency_fractions", "Faradaic efficiency", "%", 100.),
    ):
        points, sources = [], {}
        missing = 0
        for i, row in enumerate(series["windows"]):
            start, end = row["window_s"]
            raw = row[metric].get(name)
            value = raw * scale if raw is not None else None
            missing += value is None
            # The two endpoints are one observation; never interpolate across windows.
            if points:
                points.append(PlotPoint(x=start, y=None))
            point_id = f"window-{i+1}"
            points.extend([PlotPoint(point_id=point_id, x=start, y=value), PlotPoint(x=end, y=value)])
            sources[point_id] = dict(
                window_s=[start, end], signed_charge_c=row["signed_charge_c"], warnings=row["warnings"],
                unavailable=row["unavailable"], missing=name in row["missing_products"],
                inventory_umol=row["inventory_umol"].get(name), net_amount_mol=row["net_amounts_mol"].get(name),
                metric=metric, raw_value=raw, display_scale=scale,
            )
        status = "unavailable" if missing == len(sources) else "partial" if missing else "ok"
        source = PlotSource(source_ref=dict(species=name, condition_id=table["condition_id"],
                                           liquid_sha256=table["sha256"], current_sha256=table["current_trace"]["sha256"]),
                            point_sources=sources, analysis_input_identity={"electrolysis": context},
                            data_status=status, data_note="One liquid assay series; windows are not independent repeats.")
        doc = ScientificPlot(
            figure_id=f"liquid-{key}-{token[:16]}",
            title=f"{name} | single run {table['condition_id']} | {table['potential_v']:g} V vs {table['potential_scale']}"
                  + (f"\n{missing} unavailable windows (gaps)" if missing else ""),
            x_axis=PlotAxis(label="Collection time", unit="s", bounds=tuple(cfg.collection_window_s)),
            y_axis=PlotAxis(label=label, unit=unit),
            datasets=[PlotDataset(dataset_id=key, label=name, x_unit="s", y_unit=unit, points=points, source=source)],
        )
        plots[key] = dict(document=doc.model_dump(mode="json"), figure_identity=doc.identity(), status=status)
    return plots


def _replicates(request, selected):
    """Separate equal-run and charge-weighted estimates on the same measured subset."""
    runs, sources, conditions = {}, set(), set()
    area = request.faradaic.electrode_area
    for key, (_, table, cfg) in selected.items():
        if cfg.charge_source in sources:
            raise ValueError("duplicate_batch_charge_source")
        sources.add(cfg.charge_source)
        conditions.add((table["potential_v"], table["potential_scale"], tuple(cfg.collection_window_s)))
        result = _faradaic(request, {}, table, cfg)
        runs[key] = dict(records=table["records"], charge_source=cfg.charge_source, charge_c=cfg.absolute_charge_c,
                         fractions=result.get("efficiency_fractions", {}), warnings=result.get("warnings", []),
                         product_charge_c=result.get("signed_charge_c", {}), unavailable=result.get("reason"))
        if area:
            current = result.get("window_mean_current", {})
            runs[key]["partial_magnitude_a_per_cm2"] = current.get("partial_magnitude_a_per_cm2", {})
    if len(conditions) != 1:
        raise ValueError("batch_replicates_require_matching_potential_scale_and_window")
    products = {}
    for name in request.products:
        included = [k for k, r in runs.items() if r["fractions"].get(name) is not None]
        excluded = {k: r["unavailable"] or ("net_consumption" if name in r["fractions"] else "missing_amount")
                    for k, r in runs.items() if r["fractions"].get(name) is None}
        summary = products[name] = dict(included=included, excluded=excluded)
        if len(included) < 2 or "net_consumption" in excluded.values():
            summary["status"] = "insufficient_repeats" if len(included) < 2 else "net_consumption"
            continue
        fractions = [runs[k]["fractions"][name] for k in included]
        charge = math.fsum(runs[k]["charge_c"] for k in included)
        summary.update(
            status="partial" if excluded else "evaluated", included_charge_c=charge,
            arithmetic_mean=mean(fractions), sample_sd=stdev(fractions), observed_range=[min(fractions), max(fractions)],
            pooled_efficiency=math.fsum(runs[k]["product_charge_c"][name] for k in included) / charge,
        )
        if area:
            densities = [runs[k]["partial_magnitude_a_per_cm2"].get(name) for k in included]
            if None in densities:
                summary["density_unavailable"] = "missing_current_density_for_included_run"
            else:
                summary["partial_magnitude_a_per_cm2"] = dict(
                    arithmetic_mean=mean(densities), sample_sd=stdev(densities),
                    observed_range=[min(densities), max(densities)])
    return dict(evidence=request.batch_replicates.evidence, runs=runs, products=products,
                shared_electrode_area=area.model_dump() if area else None,
                scope="selected_runs_only_independence_declared_not_verified")


def review_flows(data, *, read=None):
    request = FlowReview.model_validate(data)
    batch = request.mode == "batch_net_amounts"
    listing = request.flow_table is not None and request.flow_table.operation == "list_conditions"
    plot_species = request.flow_table.sample_plot_species if request.flow_table else None
    if plot_species and (request.flow_table.split_sample_s != "all" or plot_species not in request.products):
        raise ValueError("sample_plot_requires_listed_product_and_all_intervals")
    if request.flow_table and request.flow_table.cumulative_net:
        if (not batch or listing or request.batch_replicates or request.flow_table.liquid_inventory
                or plot_species or request.flow_table.split_sample_s != "all" or not request.flow_table.current_trace):
            raise ValueError("cumulative_net_requires_one_batch_current_trace_and_all_intervals")
    elif request.flow_table and request.flow_table.split_sample_s is not None and (
            not batch or listing or request.batch_replicates or not request.flow_table.liquid_inventory
            or not request.flow_table.current_trace):
        raise ValueError("split_requires_one_liquid_inventory_and_current_trace")
    if (request.flow_table and request.flow_table.current_trace and not listing
            and not isinstance(request.faradaic, TableCharge)):
        raise ValueError("current_trace_requires_charge_from_flow_table")
    if listing:
        if len(set(request.products)) != len(request.products):
            raise ValueError("distinct_flow_reactant_and_products_required")
        if not batch or request.flow_table.condition_id or request.faradaic or request.batch_replicates:
            raise ValueError("list_batch_conditions_without_selection_or_review")
    elif request.flow_table and not request.flow_table.condition_id:
        raise ValueError("flow_table_condition_id_required")
    if request.batch_replicates and not batch:
        raise ValueError("batch_replicates_require_net_amounts_mode")
    if batch:
        table_charge = isinstance(request.faradaic, TableCharge) and request.faradaic.amount_basis == "net_amounts_mol"
        if (request.reactant is not None or request.outlet_reconstruction or request.species or not request.flow_table
                or request.unit not in MOL or not (listing or table_charge)):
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
            selected = _from_table(request, read)
            if listing:
                return selected
            flows, extra["flow_table"], cfg = selected[request.flow_table.condition_id]
        except csv.Error as exc:
            raise ValueError("invalid_flow_table_csv") from exc
    ref, products = request.reactant, request.products
    if len(set(products)) != len(products) or ref in products:
        raise ValueError("distinct_flow_reactant_and_products_required")
    if batch:
        if plot_species:
            extra["sample_plots"] = _sample_plots(request, extra["flow_table"], cfg, plot_species)
        if request.batch_replicates:
            extra["batch_replicates"] = _replicates(request, selected)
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
