"""Cross-check explicitly selected batch flow_review receipts without integrating again."""

import csv
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path, PureWindowsPath


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def receipt(path, kind="batch_net_amounts"):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data = data.get("response", data)
    if "required_followups" in data:
        require(data["status"] == "ok", "need successful flow_review receipt")
        data, = data["required_followups"]
    require(data["type"] == kind, f"need {kind} results")
    return data


def intervals_csv(path):
    """Export saved interval values, never integrate the trace or difference cumulative FE."""
    from chem_compute_campaign.kinetic_sweep_artifact import _cell

    result = receipt(path)
    table, fe, products = result["flow_table"], result["faradaic"], result["products"]
    series, trace, src = table["sample_intervals"], table["current_trace"], fe["source"]
    require(series["split_sample_s"] == "all" and series["windows"], "need split_sample_s=all receipt")
    require(table["condition_id"] == src["condition_id"] and src["collection_window_s"] == src["charge_window_s"]
            and len(set(products)) == len(products) and set(products) == src["electron_equivalents"].keys(),
            "inconsistent condition, windows or products")
    cursor, stop = src["collection_window_s"]
    rows, total = [], 0.
    for row in series["windows"]:
        start, end = row["window_s"]
        dt = end - start
        require(start == cursor and math.isfinite(dt) and dt > 0, "inconsistent interval boundaries")
        cursor = end
        q = row["signed_charge_c"]
        total += q
        require(math.isfinite(q) and total == row["cumulative_signed_charge_c"], "interval charge mismatch")
        amounts, rates, shares = row["net_amounts_mol"], row["window_mean_net_rates_mol_s"], row["efficiency_fractions"]
        require(amounts.keys() == rates.keys() and shares.keys() <= amounts.keys() <= set(products)
                and set(products) - amounts.keys() == set(row["missing_products"]), "inconsistent measured products")
        for name in products:
            amount, rate, share = amounts.get(name), rates.get(name), shares.get(name)
            hourly = None if rate is None else rate * 3.6e9  # mol/s to micromol/h
            if amount is not None:
                require(math.isfinite(hourly) and math.isclose(rate * dt, amount), "interval rate mismatch")
            reason = ("unmeasured" if amount is None else "net_consumption" if amount < 0 else row["unavailable"])
            require((share is None) == bool(reason), "inconsistent interval FE availability")
            if share is not None:
                require(q and math.isfinite(share) and share >= 0, "invalid interval FE")
                if "faraday_c_per_mol" in fe:
                    require(math.isclose(share * abs(q), amount * fe["faraday_c_per_mol"] * src["electron_equivalents"][name]),
                            "interval FE mismatch")
            rows.append(dict(
                condition_id=table["condition_id"], species=name, start_s=start, end_s=end, duration_s=dt,
                interval_net_mol=amount, mean_net_rate_mol_s=rate, mean_net_rate_umol_h=hourly,
                fe_percent=None if share is None else share * 100, fe_unavailable=reason,
                interval_signed_charge_c=q, cumulative_net_mol=row["cumulative_net_amounts_mol"].get(name),
                cumulative_signed_charge_c=total, warnings=row["warnings"], boundary=result["boundary"],
                potential_v=table["potential_v"], potential_scale=table["potential_scale"],
                electrons_per_product=src["electron_equivalents"][name], scope=series["scope"],
                basis=series["boundary_basis"], amount_source=src["amount_source"], charge_source=src["charge_source"],
                table_sha256=table["sha256"], current_sha256=trace["sha256"],
            ))
    require(cursor == stop and math.isclose(total, trace["signed_charge_c"])
            and math.isclose(abs(total), src["absolute_charge_c"]), "intervals do not span the saved charge window")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({k: _cell(v) for k, v in row.items()} for row in rows)
    return output.getvalue()


def check(liquid, current, early, late, whole):
    raw = Path(liquid).read_bytes()
    hashes = hashlib.sha256(raw).hexdigest(), hashlib.sha256(Path(current).read_bytes()).hexdigest()
    sheet = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True))
    windows, identities, ids, inventories, amounts, charges = [], [], [], [], [], []
    for path in (early, late, whole):
        result = receipt(path)
        require(result["unit"] == "umol", "need umol liquid results")
        table, fe = result["flow_table"], result["faradaic"]
        trace, source = table["current_trace"], fe["source"]
        require((table["sha256"], trace["sha256"]) == hashes, "archive CSV digest mismatch")
        key = table["condition_id"]
        require(key == source["condition_id"], "receipt condition mismatch")
        ids.append(key)
        identities.append((result["boundary"], table["potential_v"], table["potential_scale"],
                           trace["polarity"], source["charge_source"], source["electron_equivalents"]))
        start, end = source["collection_window_s"]
        require(start < end and source["charge_window_s"] == [start, end], "unmatched collection/charge window")
        windows.append((start, end))
        q = trace["signed_charge_c"]
        require(math.isfinite(q) and abs(q) == source["absolute_charge_c"] > 0, "inconsistent charge")
        charges.append(q)
        require(set(fe["net_amounts_mol"]) == set(result["products"]) == set(source["electron_equivalents"]),
                "need measured amounts for the same listed products")
        amounts.append(fe["net_amounts_mol"])
        records = [(i, row) for i, row in enumerate(sheet, 1) if row["condition_id"].strip() == key]
        require([i for i, _ in records] == table["records"], "receipt row mismatch")
        events = {name: [] for name in result["products"]}
        for _, row in records:
            name = row["species"].strip()
            if name in events:
                require(row["boundary"].strip() == result["boundary"] and
                        (float(row["collection_start_s"]), float(row["collection_end_s"])) == (start, end),
                        "mismatched inventory boundary or window")
                events[name].append((row["event"].strip(), float(row["time_s"]), float(row["volume_mL"]),
                                     float(row["concentration_mM"])))
        for series in events.values():
            require(series and series[0][:2] == ("initial", start) and series[-1][:2] == ("final", end),
                    "missing initial/final stock")
        inventories.append(events)
    require(len(set(ids)) == 3 and identities[0] == identities[1] == identities[2],
            "need distinct IDs with shared boundary, potential, reference, charge source, polarity and products")
    (a, b), (c, d), span = windows
    require(b == c and span == (a, d), "windows do not partition the whole interval")
    products = {}
    for name in amounts[0]:
        left, right, total = (events[name] for events in inventories)
        _, _, v1, c1 = left[-1]
        _, _, v2, c2 = right[0]
        n1, n2, net = (row[name] * 1e6 for row in amounts)
        products[name] = dict(
            final_umol=v1*c1, carried_in_umol=v2*c2, carry_gap_umol=v2*c2-v1*c1,
            same_volume_and_concentration=(v1, c1) == (v2, c2),
            same_outer_stocks_and_transfers=left[:-1] + right[1:] == total,
            net_umol=[n1, n2, net], parts_minus_whole_umol=math.fsum((n1, n2, -net)),
        )
    return dict(condition_ids=ids, windows_s=windows, products=products, signed_charge_c=charges,
                parts_minus_whole_c=math.fsum((charges[0], charges[1], -charges[2])),
                scope="recorded_liquid_and_saved_charges_only_not_independent_replicates")


def current_record(result, window_s=None):
    table, fe = result["flow_table"], result["faradaic"]
    src = fe["source"]
    trace = table.get("current_trace")
    require(trace and src["condition_id"] == table["condition_id"], "need matching batch and current trace")
    start, end = src["collection_window_s"]
    require(start < end and [start, end] == src["charge_window_s"], "unmatched collection and current windows")
    require(abs(trace["signed_charge_c"]) == src["absolute_charge_c"] > 0, "inconsistent total charge")
    q = trace["signed_charge_c"]
    if window_s is not None:
        series = table.get("sample_intervals")
        require(series and result["type"] == "batch_net_amounts", "need saved interval windows")
        rows = series["windows"] if series["split_sample_s"] == "all" else [series["early"], series["late"]]
        matches = [row for row in rows if row["window_s"] == window_s]
        require(len(matches) == 1 and start <= window_s[0] < window_s[1] <= end,
                "need one exact saved window in each receipt")
        start, end = window_s
        fe = matches[0]
        q = fe["signed_charge_c"]
        require(0 < abs(q) <= src["absolute_charge_c"] and q * trace["signed_charge_c"] > 0,
                "inconsistent interval charge")
    else:
        require(fe["status"] in ("review", "evaluated"), "need measured window currents")
    mean = fe.get("window_mean_current")
    require(mean and end - start == mean["duration_s"] and
            math.isclose(mean["total_magnitude_a"] * (end - start), abs(q)), "need consistent window currents")
    if window_s is not None:
        require(mean.get("electrode_area") == src.get("electrode_area"), "unmatched interval electrode area")
        for name, current in mean["partial_magnitude_a"].items():
            require(math.isclose(current, fe["efficiency_fractions"][name] * mean["total_magnitude_a"]),
                    "inconsistent interval partial current")
    measured = fe["net_amounts_mol"]
    listed = result["products"] if result["type"] == "batch_net_amounts" else result["listed_molar_share"]["species"]
    require(set(measured) <= set(listed) == set(src["electron_equivalents"]), "unmatched listed products")
    require(set(mean["partial_magnitude_a"]) == {k for k, n in measured.items() if n >= 0},
            "partial currents must match measured net production")
    return dict(condition_id=table["condition_id"], boundary=result["boundary"], window_s=[start, end],
                potential_v=table["potential_v"], potential_scale=table["potential_scale"],
                polarity=trace["polarity"], charge_source=src["charge_source"],
                table_sha256=table["sha256"], trace_sha256=trace["sha256"],
                electron_equivalents=src["electron_equivalents"], warnings=fe["warnings"],
                missing_products=sorted(set(listed) - measured.keys()),
                net_consumed_products=[k for k, n in measured.items() if n < 0],
                net_rate_mol_s={k: n / (end - start) for k, n in measured.items()},
                efficiency_fraction={k: fe["efficiency_fractions"][k] for k in mean["partial_magnitude_a"]},
                charge_gap_c=fe["charge_minus_signed_products_c"], current=mean)


class PhaseOverlap(ValueError):
    """Keep the original phase values readable even though no combined balance is safe."""

    def __init__(self, details):
        super().__init__("overlapping products: verify identity and independent collection before adding")
        self.details = details


def _product_key(label):
    # Match explicit phase annotations; keep case (CO vs Co), charge and structure.
    return re.sub(r"\s*\((?:aq|g|l)\)$", "", label.strip()).translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))


def _confirmed_pair(proof, digest, components, overlaps, q, duration):
    """Only a named, measured pair may be pooled, never all formula matches."""
    fields = {"pair_sha256", "species", "liquid_product", "gas_product", "identity_source",
              "liquid_collector", "gas_collector", "disjoint_source"}
    require(isinstance(proof, dict) and set(proof) == fields and
            all(isinstance(v, str) and v.strip() for v in proof.values()), "incomplete disjoint collection evidence")
    require(proof["pair_sha256"] == digest, "evidence belongs to different receipts")
    require(proof["liquid_collector"].strip().casefold() != proof["gas_collector"].strip().casefold(),
            "need distinct collection points")
    names = {p: proof[p + "_product"] for p in components}
    require(all(names[p] in components[p] for p in components), "unknown product in phase evidence")
    require(all(hit["first"] == dict(phase="liquid", name=names["liquid"]) and
                hit["second"] == dict(phase="gas", name=names["gas"]) for hit in overlaps),
            "other unresolved overlapping products")
    parts = [components[p][names[p]] for p in components]
    require(all(part["status"] == "measured" for part in parts), "need measured net formation at both collectors")
    require(parts[0]["electrons"] == parts[1]["electrons"], "different electron counts")
    products = {name: row for phase, rows in components.items() for name, row in rows.items() if name != names[phase]}
    species = proof["species"].strip()
    require(_product_key(species) not in {_product_key(k) for k in products}, "combined label already in use")
    charge = math.fsum(part["signed_charge_c"] for part in parts)
    products[species] = dict(phase="liquid_and_gas", status="measured", electrons=parts[0]["electrons"],
                             net_mol=math.fsum(part["net_mol"] for part in parts), signed_charge_c=charge,
                             efficiency_fraction=charge/q, partial_magnitude_a=charge/duration)
    return products


def combine_phases(liquid, gas, disjoint=None):
    """One electrode, one current integral, disjoint net products in two archived observations."""
    batch, flow = receipt(liquid), receipt(gas, "flow_review")
    left, right = current_record(batch), current_record(flow)
    for key in ("condition_id", "boundary", "window_s", "potential_v", "potential_scale", "polarity",
                "charge_source", "trace_sha256"):
        require(left[key] == right[key], f"unmatched {key}")
    trace = batch["flow_table"]["current_trace"]
    require(trace == flow["flow_table"]["current_trace"] and trace["formula"] == "trapezoid"
            and trace["current_unit"] in {"A", "mA", "uA", "µA", "μA"} and len(left["trace_sha256"]) == 64,
            "need the same integrated total-current record")
    q = abs(trace["signed_charge_c"])
    require(trace["polarity"] == ("negative" if trace["signed_charge_c"] < 0 else "positive"),
            "inconsistent polarity")
    duration = left["current"]["duration_s"]
    components, labels, overlaps = {}, {}, []
    for phase, result, rec in (("liquid", batch, left), ("gas", flow, right)):
        fe = result["faradaic"]
        src = fe["source"]
        basis = src["amount_basis"]
        unit = result["unit"].split("/")
        require(unit[0] in {"mol", "kmol", "mmol", "umol", "µmol", "μmol", "nmol"} and (
            (phase == "liquid" and len(unit) == 1 and basis == "net_amounts_mol") or
            (phase == "gas" and len(unit) == 2 and unit[1] in {"s", "min", "h"}
             and basis in {"constant_flow", "window_mean_flow"} and result["listed_molar_share"]["unit"] == result["unit"])
        ), f"invalid {phase} net-amount basis or unit")
        require(src["amount_source"] and src["electron_source"], "missing assay or electron-count evidence")
        require(set(fe["net_amounts_mol"]) == set(fe["signed_charge_c"]) and
                set(rec["missing_products"]) == set(fe.get("missing_products", [])), "inconsistent measured products")
        products = components[phase] = {}
        for name, z in rec["electron_equivalents"].items():
            key = _product_key(name)
            aliases = {key}
            if phase == "gas":
                # Gas names may be assay labels; the flow receipt also declares the formula.
                aliases.add(_product_key(flow["species"][name]["formula"]))
            for alias in sorted(aliases):
                if alias in labels and (alias == key or labels[alias]["phase"] == "liquid"):
                    overlaps.append(dict(match=alias, first=labels[alias], second=dict(phase=phase, name=name)))
            labels[key] = dict(phase=phase, name=name)
            if name in rec["missing_products"]:
                products[name] = dict(phase=phase, status="unmeasured", electrons=z)
                continue
            n, charge = fe["net_amounts_mol"][name], fe["signed_charge_c"][name]
            require(type(z) is int and z > 0 and math.isclose(charge, z * n * fe["faraday_c_per_mol"]),
                    "inconsistent product charge")
            products[name] = dict(phase=phase, status="net_consumption" if n < 0 else "measured",
                                  net_mol=n, electrons=z, signed_charge_c=charge,
                                  efficiency_fraction=charge/q if n >= 0 else None,
                                  partial_magnitude_a=charge/duration if n >= 0 else None)
    digest = hashlib.sha256(json.dumps([batch, flow], sort_keys=True, allow_nan=False).encode()).hexdigest()
    evidence = dict(pair_sha256=digest, amount_sources={"liquid": batch["faradaic"]["source"]["amount_source"],
                                                        "gas": flow["faradaic"]["source"]["amount_source"]})
    if disjoint is not None:
        products = _confirmed_pair(disjoint, digest, components, overlaps, q, duration)
        evidence.update(declared_disjoint=disjoint, phase_products=components,
                        electron_sources={"liquid": batch["faradaic"]["source"]["electron_source"],
                                          "gas": flow["faradaic"]["source"]["electron_source"]})
    elif overlaps:
        raise PhaseOverlap(dict(
            status="review_product_identity_and_collection", condition_id=left["condition_id"],
            window_s=left["window_s"], charge_source=left["charge_source"], absolute_charge_c=q,
            possible_overlaps=overlaps, phase_products=components,
            **evidence,
            total_listed_efficiency_fraction=None, charge_minus_measured_formation_c=None,
        ))
    else:
        products = components["liquid"] | components["gas"]
    formed = math.fsum(p["signed_charge_c"] for p in products.values() if p["status"] == "measured")
    complete = all(p["status"] == "measured" for p in products.values())
    area = left["current"].get("electrode_area")
    if area and area == right["current"].get("electrode_area"):
        evidence["electrode_area"] = area
    return dict(condition_id=left["condition_id"], boundary=left["boundary"], window_s=left["window_s"],
                potential_v=left["potential_v"], potential_scale=left["potential_scale"],
                charge_source=left["charge_source"], current_trace=trace, absolute_charge_c=q,
                tables_sha256=[left["table_sha256"], right["table_sha256"]], products=products, **evidence,
                total_listed_efficiency_fraction=formed/q if complete else None,
                measured_formation_fraction=formed/q, charge_minus_measured_formation_c=q-formed,
                mean_total_magnitude_a=q/duration, mean_gap_a=(q-formed)/duration,
                scope="measured_net_formation_only_no_renormalization_or_assignment_of_gap")


def _phase_record(liquid, gas, proof=None):
    pair = combine_phases(liquid, gas, proof)
    rows = pair["products"]
    duration = pair["window_s"][1] - pair["window_s"][0]
    partial = {k: v["partial_magnitude_a"] for k, v in rows.items() if v["status"] == "measured"}
    mean = dict(total_magnitude_a=pair["mean_total_magnitude_a"], partial_magnitude_a=partial,
                signed_charge_gap_per_s_a=pair["mean_gap_a"], duration_s=duration)
    area = pair.get("electrode_area")
    if area:
        require(area["cm2"] > 0, "need positive electrode areas")
        mean.update(electrode_area=area, total_magnitude_a_per_cm2=pair["mean_total_magnitude_a"]/area["cm2"],
                    partial_magnitude_a_per_cm2={k: v/area["cm2"] for k, v in partial.items()})
    return dict(**pair, polarity=pair["current_trace"]["polarity"], current=mean,
                charge_gap_c=pair["charge_minus_measured_formation_c"],
                missing_products=sorted(k for k, v in rows.items() if v["status"] == "unmeasured"),
                net_consumed_products=sorted(k for k, v in rows.items() if v["status"] == "net_consumption"),
                net_rate_mol_s={k: v["net_mol"]/duration for k, v in rows.items() if "net_mol" in v},
                efficiency_fraction={k: rows[k]["efficiency_fraction"] for k in partial},
                electron_equivalents={k: v["electrons"] for k, v in rows.items()})


def compare_currents(first, second, *other_pair, proofs=(None, None), window_s=None):
    require(not other_pair or window_s is None, "interval windows require two batch receipts")
    if other_pair:
        left = _phase_record(first, second, proofs[0])
        right = _phase_record(*other_pair, proofs[1])
        require(all(v["phase"] == right["products"].get(k, {}).get("phase")
                    for k, v in left["products"].items()), "unmatched collection phases")
    else:
        left, right = current_record(receipt(first), window_s), current_record(receipt(second), window_s)
    for key in ("boundary", "window_s", "potential_scale", "polarity", "electron_equivalents"):
        require(left[key] == right[key], f"unmatched {key}")
    require(left["condition_id"] != right["condition_id"] and left["charge_source"] != right["charge_source"],
            "select distinct conditions and charge records")
    a, b = left["current"], right["current"]
    same_coverage = left["missing_products"] == right["missing_products"]
    if other_pair:
        same_coverage = same_coverage and left["net_consumed_products"] == right["net_consumed_products"]

    def delta(unit, area_a=1., area_b=1.):
        x, y = a["partial_magnitude_" + unit], b["partial_magnitude_" + unit]
        return dict(total=b["total_magnitude_" + unit] - a["total_magnitude_" + unit],
                    products={k: y[k] - x[k] if k in x and k in y else None for k in left["electron_equivalents"]},
                    signed_gap=(b["signed_charge_gap_per_s_a"] / area_b - a["signed_charge_gap_per_s_a"] / area_a
                                if same_coverage else None))

    diff = dict(mean_a=delta("a"), charge_gap_c=right["charge_gap_c"] - left["charge_gap_c"] if same_coverage else None)
    metrics = ["net_rate_mol_s", "efficiency_fraction"]
    area_a, area_b = a.get("electrode_area"), b.get("electrode_area")
    if not area_a or not area_b or area_a["basis"] != area_b["basis"]:
        diff["density_unavailable"] = "missing_area_or_different_bases"
    else:
        diff["area_basis"] = area_a["basis"]
        for record, area in ((left, area_a), (right, area_b)):
            require(area["cm2"] > 0, "need positive electrode areas")
            record["net_rate_mol_s_per_cm2"] = {k: rate / area["cm2"] for k, rate in record["net_rate_mol_s"].items()}
        metrics.append("net_rate_mol_s_per_cm2")
        diff["mean_a_per_cm2"] = delta("a_per_cm2", area_a["cm2"], area_b["cm2"])
    for key in metrics:
        diff[key] = {k: right[key][k] - left[key][k] if k in left[key] and k in right[key] else None
                     for k in left["electron_equivalents"]}
    for record in (left, right):
        if not other_pair:
            record["total_listed_efficiency_fraction"] = (math.fsum(record["efficiency_fraction"].values())
                if not record["missing_products"] and not record["net_consumed_products"] else None)
    totals = [r["total_listed_efficiency_fraction"] for r in (left, right)]
    diff["total_listed_efficiency_fraction"] = totals[1] - totals[0] if None not in totals else None
    if not same_coverage:
        diff["gap_unavailable"] = "different_measured_product_sets"
    return dict(first=left, second=right, second_minus_first=diff,
                scope="window_mean_magnitudes_only_no_assignment_of_charge_gap_or_cause")


def replay_plot(path, response=None):
    """Prepare a pinned flow_review, or compare a fresh MCP reply. Never open paths from the plot."""
    from chem_compute_core.scientific_plot import ScientificPlot

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    doc = ScientificPlot.model_validate(raw.get("document", raw))
    dataset, = doc.datasets
    metric = dataset.dataset_id
    require(metric in {"net_rate", "fe"} and doc.figure_id.startswith(f"liquid-{metric}-"),
            "expected a liquid sample plot")
    source = dataset.source
    context = source.analysis_input_identity["electrolysis"]
    ref = source.source_ref
    trace, cfg = context["current_trace"], context["faradaic"]
    require(context["species"] == ref["species"] and context["condition_id"] == ref["condition_id"]
            and cfg["condition_id"] == context["condition_id"], "inconsistent plot source")
    for key, table in (("liquid", context), ("current", trace)):
        file = PureWindowsPath(table["path"])
        require(not file.anchor and ".." not in file.parts and file.suffix.lower() == ".csv",
                "expected project-relative CSV references")
        require(table["sha256"] == ref[key + "_sha256"] and re.fullmatch("[0-9a-f]{64}", table["sha256"]),
                f"inconsistent {key} source digest")
    task_id = "verify-" + doc.identity()
    if response is None:
        handoff = dict(
            model="flow_review", mode="batch_net_amounts", unit="umol", source=context["source"],
            boundary=context["boundary"], products=list(cfg["electron_equivalents"]),
            flow_table=dict(path=context["path"], sha256=context["sha256"], condition_id=ref["condition_id"],
                            liquid_inventory=context["liquid_inventory"], split_sample_s="all",
                            sample_plot_species=ref["species"],
                            current_trace={k: trace[k] for k in ("path", "sha256", "polarity", "alignment_source")}),
            faradaic=dict(charge_from="flow_table", **{k: cfg[k] for k in (
                "amount_basis", "amount_source", "electron_source", "electron_equivalents", "electrode_area") if k in cfg}),
        )
        return dict(task=dict(task_id=task_id, task_family="microkinetics", gate_status="PASS", handoff=handoff))

    reply = json.loads(Path(response).read_text(encoding="utf-8"))
    require(reply["task_id"] == task_id, "expected the flow_review response for this archived figure")
    result = dict(archived_identity=doc.identity(), archived_source=ref, scope="compared_with_supplied_reply_only")
    if reply["status"] != "ok":
        issues = reply.get("caveats", [])
        reasons = {"flow_table_sha256_mismatch": "liquid_changed", "current_trace_sha256_mismatch": "current_changed",
                   "file_not_found": "source_missing"}
        return dict(result, status=next((v for k, v in reasons.items() if k in issues), "unverified"), issues=issues)

    record, = reply["required_followups"]
    actual = record["sample_plots"][metric]
    fresh = ScientificPlot.model_validate(actual["document"])
    require(fresh.identity() == actual["figure_identity"] and fresh.datasets[0].source.source_ref == ref,
            "unexpected replay source or figure identity")
    return dict(result, status="matched" if doc.identity() == fresh.identity() else "figure_differs",
                replay_identity=fresh.identity(), points_match=dataset.points == fresh.datasets[0].points,
                evidence_matches=source == fresh.datasets[0].source)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--intervals-csv":
            sys.stdout.write(intervals_csv(sys.argv[2]))
            sys.exit(0)
        if len(sys.argv) in (3, 4) and sys.argv[1] == "--plot":
            output = replay_plot(*sys.argv[2:])
        elif len(sys.argv) == 7 and sys.argv[1] == "--currents" and sys.argv[4] == "--window-s":
            output = compare_currents(*sys.argv[2:4], window_s=[float(v) for v in sys.argv[5:]])
        elif len(sys.argv) == 9 and sys.argv[1] == "--currents" and sys.argv[6] == "--disjoint":
            proofs = [json.loads(Path(p).read_text(encoding="utf-8")) if p != "-" else None for p in sys.argv[7:]]
            output = compare_currents(*sys.argv[2:6], proofs=proofs)
        elif len(sys.argv) in (4, 6) and sys.argv[1] == "--currents":
            output = compare_currents(*sys.argv[2:])
        elif len(sys.argv) == 4 and sys.argv[1] == "--phases":
            output = combine_phases(*sys.argv[2:])
        elif len(sys.argv) == 6 and sys.argv[1] == "--phases" and sys.argv[4] == "--disjoint":
            output = combine_phases(sys.argv[2], sys.argv[3], json.loads(Path(sys.argv[5]).read_text(encoding="utf-8")))
        elif len(sys.argv) == 6 and sys.argv[1] != "--phases":
            output = check(*sys.argv[1:])
        else:
            sys.exit("Expected --intervals-csv reply.json OR --plot archive.plot.json [reply.json] OR liquid.csv current.csv early.json late.json whole.json OR --currents first.json second.json [--window-s start end]"
                     " OR --currents liquid1 gas1 liquid2 gas2 [--disjoint proof1 proof2] OR --phases liquid.json gas.json [--disjoint evidence.json]")
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
    except PhaseOverlap as exc:
        print(json.dumps(exc.details, ensure_ascii=False, allow_nan=False, indent=2))
        sys.exit(str(exc))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, csv.Error, OverflowError) as exc:
        sys.exit(f"Cannot compare archived windows: {exc}")
