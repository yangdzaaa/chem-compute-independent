"""Compare separately evaluated thermochemical conditions without pooling energies."""

import math
from collections import Counter

from scipy.constants import R, physical_constants

from .molecular_analysis import finite, identity
from .molecular_reactions import ERRORS, reaction_batch

F = physical_constants["Faraday constant"][0] / 1000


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


def evaluate(p, source, readers):
    snapshots = {}

    def read(path):
        if path not in snapshots:
            snapshots[path] = source(path)
        return snapshots[path]

    runs = []
    comparisons = []
    by_key = {}
    for case in p["cases"]:
        name = case["id"]
        if name in by_key:
            raise ValueError("duplicate_condition_id")
        engine = case["engine"]
        model = case["parameters"]
        row = dict(id=name, engine=engine, status="blocked")
        by_key[name] = (row, model)
        runs.append(row)
        try:
            version, reader = readers[engine]
            result = reaction_batch(engine, version, model, read, reader)
            row.update(result)
            row["closures"] = []
            labels = {}
            sigma = case.get("independent_sigma_kj_mol")
            for definition, r in zip(model["reactions"], row["reactions"], strict=True):
                if r["label"] in labels:
                    raise ValueError("duplicate_reaction_label")
                labels[r["label"]] = r
                if r["status"] == "blocked":
                    continue
                c = coefficients(definition)
                r["stoichiometry"] = dict(c)
                r["cycle_energy_kj_mol"] = (
                    math.fsum(v * row["ensembles"][k]["g_hartree"] for k, v in c.items())
                    * physical_constants["Hartree energy"][0]
                    * physical_constants["Avogadro constant"][0]
                    / 1000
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
                        if reference_sigma is not None:
                            r["combined_sigma_pka" if r["kind"] == "pka" else "combined_sigma_v"] = (
                                math.hypot(err, F * reference_sigma) / factor
                            )
            for cycle in case.get("cycles", []):
                terms = cycle["terms"]
                net = Counter()
                for label, w in terms.items():
                    if type(w) is not int or not w or labels[label]["status"] != "complete":
                        raise ValueError("complete_signed_cycle_terms_required")
                    for k, v in labels[label]["stoichiometry"].items():
                        net[k] += v * w
                if len(terms) < 2 or any(net.values()):
                    raise ValueError("nonclosing_stoichiometry")
                residual = math.fsum(
                    w * labels[label]["cycle_energy_kj_mol"] for label, w in terms.items()
                )
                row["closures"].append(dict(terms=terms, residual_kj_mol=residual, scope="molecular_gibbs_terms"))
        except ERRORS as exc:
            row.update(status="blocked", reason=str(exc))
    for left, right in p.get("compare", []):
        item = dict(left=left, right=right, status="blocked")
        comparisons.append(item)
        try:
            a, x = by_key[left]
            b, y = by_key[right]

            def context(m):
                return {
                    **{k: v for k, v in m.items() if k != "species"},
                    "species": {
                        n: {k: v for k, v in d.items() if k != "conformers"}
                        for n, d in m["species"].items()
                    },
                }

            if a["status"] != "complete" or b["status"] != "complete" or context(x) != context(y):
                raise ValueError("incompatible_conditions_or_incomplete")

            def levels(run):
                return [
                    (c["species"], c["degeneracy"], c["energy_scope"], "fragments" in c)
                    for c in run["conformers"]
                ]

            if levels(a) != levels(b):
                raise ValueError("incompatible_ensemble_models")
            item.update(
                status="compared",
                right_minus_left_kj_mol={
                    v["label"]: v["cycle_energy_kj_mol"] - u["cycle_energy_kj_mol"]
                    for u, v in zip(a["reactions"], b["reactions"], strict=True)
                },
            )
        except ERRORS as exc:
            item["reason"] = str(exc)
    return dict(
        schema_version="molecular.cycles.v1",
        runs=runs,
        comparisons=comparisons,
        analysis_id=identity([p, [r.get("analysis_id") for r in runs]]),
        scientifically_qualified=False,
    )
