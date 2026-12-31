"""Compare separately evaluated thermochemical conditions without pooling energies."""

import math
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from threading import Lock
from typing import Any

from scipy.constants import R, physical_constants

from .molecular_analysis import finite, identity
from .molecular_reactions import (
    ERRORS,
    check_thermal_reference,
    checked_population,
    reaction_batch,
    standard_shift_hartree,
)

F = physical_constants["Faraday constant"][0] / 1000
KJ_PER_HARTREE = physical_constants["Hartree energy"][0] * physical_constants["Avogadro constant"][0] / 1000


def coefficients(spec):
    if "exchange" not in spec:
        c = Counter(spec["products"])
        c.subtract(spec["reactants"])
        return c
    args = spec["exchange"]
    c = Counter({args["final"]: 1, args["initial"]: -1})
    if "reference_initial" in args:
        c[args["reference_initial"]] += 1
        c[args["reference_final"]] -= 1
    return c


def close_cycle(cycle, labels, temperature, ensembles):
    terms = cycle["terms"]
    result = dict(terms=terms, status="blocked", scope=cycle.get("scope", "molecular_gibbs_terms"))
    try:
        net = Counter()
        for label, weight in terms.items():
            if type(weight) is not int or not weight or labels[label]["status"] != "complete":
                raise ValueError("complete_signed_cycle_terms_required")
            for species, coefficient in labels[label]["stoichiometry"].items():
                net[species] += coefficient * weight
        if len(terms) < 2 or any(net.values()):
            raise ValueError("nonclosing_stoichiometry")
        field = "cycle_energy_kj_mol"
        factor = 1
        if result["scope"] == "absolute_reservoir":
            slope = R * temperature * math.log(10) / (1000 * F)
            reservoirs = Counter()
            for label, weight in terms.items():
                row = labels[label]
                if row.get("reference_mode") != "absolute" or row.get("observable_reason"):
                    raise ValueError("experimental_absolute_reservoir_terms_required")
                ref = row["reference"]
                if row["electrons"]:
                    key = ("electron", ref["experimental_source"], ref["electron_ev_at_zero_v"])
                    reservoirs[key] += weight * row["electrons"]
                if row["protons"]:
                    potential = ref["proton_ev_at_ph_zero"] - slope * (row["ph"] or 0)
                    key = ("proton", ref["experimental_source"], potential)
                    reservoirs[key] += weight * row["protons"]
            if any(reservoirs.values()):
                raise ValueError("nonclosing_reservoir_conditions_or_stoichiometry")
            field, factor = "cycle_delta_g_ev", F
        elif result["scope"] != "molecular_gibbs_terms":
            raise ValueError("unsupported_cycle_scope")
        result.update(status="closed", residual_kj_mol=factor * math.fsum(
            weight * labels[label][field] for label, weight in terms.items()
        ))
        if result["scope"] == "molecular_gibbs_terms":
            for field, output, factor in (
                ("h_hartree", "residual_h_kj_mol", KJ_PER_HARTREE),
                ("s_j_mol_k", "residual_s_j_mol_k", 1),
            ):
                values = {species: ensembles[species].get(field) for species in net}
                result[output] = (
                    factor * math.fsum(
                        weight * math.fsum(coeff * values[name] for name, coeff in labels[label]["stoichiometry"].items())
                        for label, weight in terms.items()
                    )
                    if all(finite(value) for value in values.values()) else None
                )
    except ERRORS as exc:
        result["reason"] = str(exc)
    return result


def _ensemble_models(run):
    def rotor_signature(conformer):
        rotor = conformer.get("integrated_rotor") or conformer.get("external_rotor")
        if rotor is None:
            return None
        return (
            rotor.get("model", "external"), rotor["method"], rotor["mode_index"],
            rotor.get("symmetry_number"),
        )

    return [
        (c["species"], c["degeneracy"], c["energy_scope"], c.get("layer_model"),
         "fragments" in c, c.get("quasi_rrho_printed", False), rotor_signature(c),
         c.get("rotational_symmetry_number"))
        for c in run["conformers"]
    ]


def _barrier_shifts(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, dict[str, float]]:
    return {
        key: {a["label"]: b[field] - a[field] for a, b in pairs}
        for key, field in (
            ("forward_barrier_shift_kj_mol", "forward_barrier_kj_mol"),
            ("reverse_barrier_shift_kj_mol", "reverse_barrier_kj_mol"),
        )
    }


def _single_point_shifts(
    left: dict[str, Any], original: dict[str, Any], right: dict[str, Any], corrected: dict[str, Any],
) -> dict[str, Any]:
    """Isolate replacement of electronic energies; never difference unrelated pathways."""
    if left["status"] != "complete" or right["status"] != "complete":
        raise ValueError("complete_barriers_required_for_single_point_comparison")
    thermal = deepcopy(corrected)
    model = thermal.pop("single_point_model", None)
    if not model or "single_point_model" in original or left["engine"] != right["engine"]:
        raise ValueError("single_point_comparison_requires_base_then_corrected")
    for species in thermal["species"].values():
        if "followup_summary" in species:
            # The same locked inventory must supply both sides of the
            # comparison. Normalize only the explicit SP selection.
            species["followup_summary"]["use_single_point"] = False
            continue
        for member in species["conformers"]:
            member.pop("single_point")
    if thermal != original:
        raise ValueError("single_point_thermal_sources_or_conditions_differ")
    if not left["reactions"] or any(
        "reactants" not in row or "products" not in row or "delta_g_kj_mol" not in row
        for row in left["reactions"]
    ):
        raise ValueError("matched_stoichiometric_reactions_required")
    pairs = list(zip(left["reactions"], right["reactions"], strict=True))
    # A balanced net equation can share the sheet with a resolved pathway.
    # Its SP shift is meaningful, but it supplies neither a TS nor a barrier.
    barriers = [(a, b) for a, b in pairs if "ts" in a]
    return {
        "status": "compared", "single_point_model": model, "analysis_ids": [left["analysis_id"], right["analysis_id"]],
        "right_minus_left_kj_mol": {a["label"]: b["delta_g_kj_mol"] - a["delta_g_kj_mol"] for a, b in pairs},
        **(_barrier_shifts(barriers) if barriers else {}),
    }


def _comparison_context(model: dict[str, Any]) -> dict[str, Any]:
    return {
        **{k: v for k, v in model.items() if k != "species"},
        "species": {
            n: {k: v for k, v in d.items() if k not in ("conformers", "followup_summary")}
            for n, d in model["species"].items()
        },
    }


def _relative_terms(row: dict[str, Any], zero: dict[str, Any]) -> dict[str, float]:
    """Differences within one case; use the actual SP energy, never add it to the low-level E."""
    e = row.get("single_point", {}).get("energy_hartree", row["electronic_hartree"])
    baseline = zero.get("single_point", {}).get("energy_hartree", zero["electronic_hartree"])
    return {
        "electronic": (e - baseline) * KJ_PER_HARTREE,
        "thermal": (row["thermal_correction_hartree"] - zero["thermal_correction_hartree"]) * KJ_PER_HARTREE,
        "qh": (row["qh_shift_hartree"] - zero["qh_shift_hartree"]) * KJ_PER_HARTREE,
    }


def _population_changes(
    left: dict[str, Any], right: dict[str, Any], x: dict[str, Any], y: dict[str, Any], *, sp: bool = False,
    common_reference: bool = False,
) -> dict[str, Any]:
    """Match the actual stationary witnesses, independent of list order or user labels."""
    if left["status"] != "complete" or right["status"] != "complete" or left["engine"] != right["engine"]:
        raise ValueError("complete_same_engine_populations_required")
    first_t, second_t = x["temperature_k"], y["temperature_k"]
    if sp:
        model = y.pop("single_point_model", None)
        if not model or x != y:
            raise ValueError("population_comparison_requires_base_then_corrected")
    else:
        x.pop("temperature_k")
        y.pop("temperature_k")
        if x != y or abs(first_t - second_t) <= .001:
            raise ValueError("population_comparison_requires_only_temperature_change")

    def inventory(run: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
        rows = run["conformers"]
        by_station = {(r["species"], r["stationary_identity"]): r for r in rows}
        if not rows or len(by_station) != len(rows):
            raise ValueError("unique_stationary_witnesses_required")
        return by_station

    a, b = inventory(left), inventory(right)
    if a.keys() != b.keys():
        raise ValueError("different_stationary_witnesses")
    references = {key[0]: key for key, r in a.items() if r["index"] == r["reference_conformer_index"]}
    changes = []
    for key, u in a.items():
        v = b[key]
        # A separately fitted rotor or fragment correction would confound the comparison.
        if (any(field in u or field in v for field in ("external_rotor", "integrated_rotor", "fragments"))
                or any(u.get(k) != v.get(k) for k in (
                    "degeneracy", "electronic_hartree", "energy_scope", "layer_model", "quasi_rrho_printed",
                    "rotational_symmetry_number", "route_corrections",
                ))):
            raise ValueError("incompatible_population_evidence")
        if sp:
            if ("single_point" in u or "single_point" not in v or any(u.get(field) != v.get(field) for field in (
                "sha256", "segment_index", "thermal_block", "optimization", "atom_map", "printed_g_hartree",
            ))):
                raise ValueError("single_point_thermal_sources_or_conditions_differ")
        elif (u.get("single_point") != v.get("single_point")
              or abs(u["observed_temperature_k"] - v["observed_temperature_k"]) <= .001):
            raise ValueError("incompatible_population_evidence")
        shift: dict[str, Any] = {}
        if sp or common_reference:
            # One physical conformer but two zeros: each run subtracts its own value for this structure.
            anchor = references[key[0]]
            left_relative = u["relative_g_kj_mol"]
            right_relative = (v["g_hartree"] - b[anchor]["g_hartree"]) * KJ_PER_HARTREE
            shift.update(reference_left_index=a[anchor]["index"], reference_right_index=b[anchor]["index"],
                         left_relative_g_kj_mol=left_relative, right_relative_g_same_reference_kj_mol=right_relative)
            if common_reference:
                lhs, rhs = _relative_terms(u, a[anchor]), _relative_terms(v, b[anchor])
                shift.update(
                    reference_rule="left_minimum_at_each_condition", reference_stationary_identity=anchor[1],
                    right_minus_left_relative_g_kj_mol=right_relative - left_relative,
                    left_standard_shift_kj_mol=u["standard_shift_hartree"] * KJ_PER_HARTREE,
                    right_standard_shift_kj_mol=v["standard_shift_hartree"] * KJ_PER_HARTREE,
                    **{f"{side}_relative_{term}_kj_mol": value
                       for side, terms in (("left", lhs), ("right", rhs)) for term, value in terms.items()},
                )
        changes.append(dict(
            **shift,
            species=key[0], stationary_identity=key[1], degeneracy=u["degeneracy"],
            left_index=u["index"], right_index=v["index"], left_weight=u["weight"], right_weight=v["weight"],
            right_minus_left_percentage_points=100 * (v["weight"] - u["weight"]),
        ))
    return dict(
        status="compared", analysis_ids=[left["analysis_id"], right["analysis_id"]],
        left_temperature_k=first_t, right_temperature_k=second_t, population_changes=changes,
        **({"single_point_model": right["conditions"]["single_point_model"]} if sp else {}),
    )


def archived_populations(report: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """Rebuild only a previously accepted comparison. No source acquisition or condition changes."""
    if (not isinstance(report, dict) or report.get("schema_version") != "molecular.cycles.v1"
            or not isinstance(selection, dict)):
        raise ValueError("saved_conformer_comparison_required")
    pair = selection.get("compare")
    matches = [item for item in report["comparisons"] if item["status"] == "compared"
               and item.get("kind") in ("temperature_populations", "single_point_populations")
               and pair == [item["left"], item["right"]]]
    cases = {run["id"]: run for run in report["runs"]}
    if len(matches) != 1 or len(cases) != len(report["runs"]):
        raise ValueError("plot_requires_unique_compared_populations")
    item = matches[0]
    a, b = cases[item["left"]], cases[item["right"]]
    for case in (a, b):
        conditions = case["conditions"]
        if set(case["ensembles"]) != {row["species"] for row in case["conformers"]}:
            raise ValueError("archived_population_comparison_mismatch")
        standard = standard_shift_hartree(conditions["temperature_k"], conditions["reference"], conditions["target"])
        for name in case["ensembles"]:
            for row in checked_population(case, name, check_reference=True):
                check_thermal_reference(conditions, row["observed_temperature_k"], row["observed_pressure_atm"])
                electronic = row.get("single_point", {}).get("energy_hartree", row["electronic_hartree"])
                thermal = row["printed_g_hartree"] - row["electronic_hartree"]
                expected = electronic + thermal + standard + row["qh_shift_hartree"]
                if any(not finite(x) or not math.isclose(x, y, rel_tol=0, abs_tol=1e-9) for x, y in (
                    (row["thermal_correction_hartree"], thermal),
                    (row["electronic_shift_hartree"] if "single_point" in row else 0, electronic - row["electronic_hartree"]),
                    (row["standard_shift_hartree"], standard), (row["g_hartree"], expected),
                )):
                    raise ValueError("archived_conformer_energy_terms_mismatch")
    checked = _population_changes(a, b, dict(a["conditions"]), dict(b["conditions"]),
                                  sp=item["kind"] == "single_point_populations", common_reference=True)
    # Older temperature panels retained weights and stationary IDs only.
    if (any(item.get(k) != v for k, v in checked.items() if k != "population_changes")
            or len(item["population_changes"]) != len(checked["population_changes"])):
        raise ValueError("archived_population_comparison_mismatch")
    for original, rebuilt in zip(item["population_changes"], checked["population_changes"], strict=True):
        if (not {"stationary_identity", "species", "left_index", "right_index", "left_weight", "right_weight"}
                <= original.keys() or any(rebuilt.get(k) != v for k, v in original.items())):
            raise ValueError("archived_population_comparison_mismatch")
    return {**report, "comparisons": [
        {**item, **checked} if other is item else other for other in report["comparisons"]
    ]}


def evaluate(p, source, readers, *, cached_parse=None, resolve_task=None):
    snapshots = {}
    parsed = {}
    lock = Lock()
    workers = p.get("workers", 1)
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("one_to_four_thermochemistry_workers_required")
    cases = p["cases"]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("duplicate_condition_id")

    def once(store, key, calculate):
        with lock:
            shared = store.get(key)
            if shared is None:
                store[key] = shared = Future()
                owner = True
            else:
                owner = False
        if owner:
            try:
                shared.set_result(calculate())
            except BaseException as error:
                shared.set_exception(error)
        return shared.result()

    def read(path):
        return once(snapshots, path, partial(source, path))

    def read_engine(engine, version, reader, path, raw, **options):
        # Each case still validates its own requested model and temperature.
        # The snapshot reader is request-local, not part of the model.
        # A cached ORCA IRC result also depends on the displaced XYZ frames.
        settings = tuple(sorted((k, v) for k, v in options.items() if k != "irc_source"))
        key = (engine, version, path, read(path)[1], settings)

        def calculate():
            try:
                if cached_parse is None:
                    return reader(path, raw, **options), False
                parse = partial(reader, path, raw, **options)
                result, reused = cached_parse(identity(key), parse)
                if reused and (trajectory := result.get("trajectory")):
                    digest = read(trajectory["path"])[1]
                    if digest != trajectory["sha256"]:
                        return cached_parse(identity((key, digest)), parse)
                return result, reused
            except ERRORS as error:
                return str(error), False

        result, _ = once(parsed, key, calculate)
        if isinstance(result, str):
            raise ValueError(result)
        return result

    def run(case):
        name = case["id"]
        engine = case["engine"]
        model = case["parameters"]
        row = dict(id=name, engine=engine, status="blocked")
        try:
            version, reader = readers[engine]
            parse = partial(read_engine, engine, version, reader)
            result = reaction_batch(engine, version, model, read, parse, resolve_task=resolve_task)
            row.update(result)
            row["closures"] = []
            labels = {}
            sigma = case.get("independent_sigma_kj_mol")
            for definition, r in zip(model.get("reactions", []), row["reactions"], strict=True):
                if r["label"] in labels:
                    raise ValueError("duplicate_reaction_label")
                labels[r["label"]] = r
                if r["status"] == "blocked":
                    continue
                c = coefficients(definition)
                r["stoichiometry"] = dict(c)
                r["cycle_energy_kj_mol"] = (
                    math.fsum(v * row["ensembles"][k]["g_hartree"] for k, v in c.items())
                    * KJ_PER_HARTREE
                )
                if sigma is not None:
                    if any(not finite(sigma[k]) or sigma[k] < 0 for k in c):
                        raise ValueError("invalid_species_uncertainty")
                    err = math.hypot(*(sigma[k] * v for k, v in c.items()))
                    r["species_sigma_kj_mol"] = err
                    if "exchange" in definition:
                        factor = (
                            R * model["temperature_k"] * math.log(10) / 1000
                            if r["kind"] == "pka"
                            else r["electrons"] * F
                        )
                        r["species_sigma_pka" if r["kind"] == "pka" else "species_sigma_v"] = (
                            err / factor
                        )
                        reference_sigma = r.get("reference_sigma_ev")
                        if reference_sigma is not None and not r.get("observable_reason"):
                            r["combined_sigma_pka" if r["kind"] == "pka" else "combined_sigma_v"] = (
                                math.hypot(err, F * reference_sigma) / factor
                            )
            for cycle in case.get("cycles", []):
                row["closures"].append(close_cycle(cycle, labels, model["temperature_k"], row["ensembles"]))
            if row["status"] == "complete" and any(c["status"] == "blocked" for c in row["closures"]):
                row["status"] = "partial"
        except ERRORS as exc:
            if "conditions" not in row and isinstance(model, dict):
                row["conditions"] = {k: v for k, v in model.items() if k not in ("species", "reactions")}
            row.update(status="blocked", reason=str(exc))
        return row

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            runs = list(pool.map(run, cases))
    else:
        runs = [run(case) for case in cases]
    comparisons = []
    by_key = {case["id"]: (row, case["parameters"]) for case, row in zip(cases, runs, strict=True)}
    for left, right in p.get("compare", []):
        item = dict(left=left, right=right, status="blocked")
        comparisons.append(item)
        try:
            a, x = by_key[left]
            b, y = by_key[right]

            if x.get("ensemble_only") is True and y.get("ensemble_only") is True:
                item["kind"] = "temperature_populations"
                item.update(_population_changes(a, b, _comparison_context(x), _comparison_context(y)))
                continue
            if a["status"] != "complete" or b["status"] != "complete" or _comparison_context(x) != _comparison_context(y):
                raise ValueError("incompatible_conditions_or_incomplete")

            if not a["reactions"] or not b["reactions"]:
                raise ValueError("reaction_comparison_requires_reactions")
            if _ensemble_models(a) != _ensemble_models(b):
                raise ValueError("incompatible_ensemble_models")
            item.update(
                status="compared",
                right_minus_left_kj_mol={
                    v["label"]: v["cycle_energy_kj_mol"] - u["cycle_energy_kj_mol"]
                    for u, v in zip(a["reactions"], b["reactions"], strict=True)
                },
            )
            # Net reaction comparisons permit different conformers. Attribute a
            # barrier shift to alternative saddles only for identical endpoints.
            matched, unmatched = [], []
            for u, v in zip(a["reactions"], b["reactions"], strict=True):
                if "ts" not in u:
                    continue
                endpoints = u["reactants"].keys() | u["products"].keys()
                if a["engine"] != b["engine"] or any(x["species"][n] != y["species"][n] for n in endpoints):
                    unmatched.append(u["label"])
                else:
                    matched.append((u, v))
            if unmatched:
                item.update(barrier_comparison_reason="different_endpoint_ensembles", skipped_barriers=unmatched)
            if matched:
                item.update(_barrier_shifts(matched), analysis_ids=[a["analysis_id"], b["analysis_id"]])
        except ERRORS as exc:
            item["reason"] = str(exc)
    for left, right in p.get("compare_single_point", []):
        item = dict(left=left, right=right, status="blocked", kind="single_point_correction")
        comparisons.append(item)
        try:
            original_run, original = by_key[left]
            corrected_run, corrected = by_key[right]
            if original.get("ensemble_only") is True and corrected.get("ensemble_only") is True:
                item["kind"] = "single_point_populations"
                item.update(_population_changes(
                    original_run, corrected_run, _comparison_context(original), _comparison_context(corrected), sp=True,
                ))
            else:
                item.update(_single_point_shifts(original_run, original, corrected_run, corrected))
        except ERRORS as exc:
            item["reason"] = str(exc)
    return dict(
        schema_version="molecular.cycles.v1",
        runs=runs,
        comparisons=comparisons,
        parsed_sources=len(parsed),
        reused_sources=sum(future.result()[1] for future in parsed.values()),
        analysis_id=identity([{key: value for key, value in p.items() if key != "workers"},
                              [r.get("analysis_id") for r in runs]]),
        scientifically_qualified=False,
    )
