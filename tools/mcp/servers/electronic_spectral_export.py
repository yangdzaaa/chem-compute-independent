"""Paginate observations without altering the feature matrix."""

import csv
import hashlib
import io
import math
from collections import defaultdict

QUANTITIES_BY_REFERENCE = {
    "E-E_F": {"dos", "occupation", "projection"},
    "E-E_F (LOBSTER)": {"cohp", "icohp", "coop", "icoop"},
    "photon": {"epsilon_real", "epsilon_imag", "absorption"},
}


def spectral_quantities(options):
    selection = options.get("selection")
    if selection is None:
        return set().union(*QUANTITIES_BY_REFERENCE.values())
    allowed = QUANTITIES_BY_REFERENCE[selection["reference"]]
    quantities = set(selection.get("quantities", allowed))
    if not quantities <= allowed:
        raise ValueError("spectral_quantity_reference_mismatch")
    if "window_ev" in selection:
        lo, hi = selection["window_ev"]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("invalid_spectral_window")
    return quantities


def selected_observation(row, quantities, selection):
    quantity, energy, reference, _, _, _, _, _, orbital, atoms, *_ = row
    window = selection.get("window_ev")
    return (
        quantity in quantities
        and reference == selection.get("reference", reference)
        and (window is None or window[0] <= energy <= window[1])
        and ("orbitals" not in selection or orbital in selection["orbitals"])
        and ("atoms_1based" not in selection or set(atoms) == set(selection["atoms_1based"]))
    )


def observations(record, source, dos, quality):
    sha = source["source_sha256"]
    for row in dos:
        if not row["spin"] or row.get("projection_error"):
            quality["pdos"] = row["missing"][0]
            continue
        for energy, value in zip(source["energy_ev"], row["density_states_per_ev"], strict=True):
            yield (
                "dos",
                energy,
                "E-E_F",
                value,
                "states/eV",
                row["spin"],
                row["site"],
                ",".join(row["species"]),
                row["orbital"],
                row["atoms"],
                None,
                None,
                sha,
            )
    band = record.pop("_bands", {})
    projection = band.get("projection", {})
    if band.get("projection_error"):
        quality["projection"] = band["projection_error"]
    if band.get("reference_warning"):
        quality["bands"] = band["reference_warning"]
    else:
        for spin, channel in band.get("channels", {}).items():
            for k, energies in enumerate(channel["energy_ev"]):
                for index, energy in enumerate(energies):
                    if "projection" in channel:
                        weight = channel["projection"][k][index]
                        if weight < 0 or weight > 1:
                            quality["projection"] = "weight_outside_unit_interval"
                        yield (
                            "projection",
                            energy,
                            "E-E_F",
                            weight,
                            "raw weight",
                            spin,
                            None,
                            projection["element"],
                            projection["orbital"],
                            [projection["atom"]],
                            k + 1,
                            index + 1,
                            sha,
                        )
                    yield (
                        "occupation",
                        energy,
                        "E-E_F",
                        channel["occupation"][k][index],
                        "fraction",
                        spin,
                        None,
                        None,
                        None,
                        [],
                        k + 1,
                        index + 1,
                        sha,
                    )
    optics = record.pop("_optics", {})
    if optics:
        if optics["negative_loss_points"]:
            quality["absorption"] = "negative_loss"
        for i, energy in enumerate(optics["photon_ev"]):
            for field, quantity, unit in (
                ("epsilon_real", "epsilon_real", "dimensionless"),
                ("epsilon_imag", "epsilon_imag", "dimensionless"),
                ("absorption_cm_inverse", "absorption", "cm^-1"),
            ):
                yield (
                    quantity,
                    energy,
                    "photon",
                    optics[field][i],
                    unit,
                    None,
                    None,
                    None,
                    None,
                    [],
                    None,
                    None,
                    sha,
                )
    for kind in ("cohp", "coop"):
        bond = record.get(kind, {})
        spectrum = bond.pop("_spectrum", None)
        if not spectrum:
            continue
        for spin, ch in spectrum["channels"].items():
            for i, energy in enumerate(spectrum["energy_ev"]):
                for quantity, value, unit in (
                    (kind, ch["raw"][i], "eV/eV" if kind == "cohp" else "1/eV"),
                    (
                        "i" + kind,
                        ch["integrated_raw"][i],
                        "eV" if kind == "cohp" else "dimensionless",
                    ),
                ):
                    yield (
                        quantity,
                        energy,
                        "E-E_F (LOBSTER)",
                        value,
                        unit,
                        spin if spectrum["spin_polarized"] else "unpolarized",
                        ",".join(bond["sites"]),
                        ",".join(source["symbols"][j - 1] for j in bond["indices"]),
                        None,
                        bond["indices"],
                        None,
                        None,
                        spectrum["source_sha256"],
                    )


def spectra(config, base, sources):
    opt = config["spectra"]
    selection = opt.get("selection", {})
    quantities = spectral_quantities(opt)
    offset = opt.get("offset", 0)
    limit = opt.get("limit", 5000)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        [
            "sample_id",
            "task_id",
            "quantity",
            "energy_ev",
            "reference",
            "value",
            "unit",
            "spin",
            "site",
            "element",
            "orbital",
            "atoms_1based",
            "k_1based",
            "band_1based",
            "source_sha256",
        ]
    )
    issues = {}
    by_id = defaultdict(list)
    if "dos" in quantities:
        for row in base["rows"]:
            by_id[row["id"]].append(row)
    n = 0

    def consume(key, record):
        nonlocal n
        quality = record.pop("_spectral_issues", {})
        quality.update(record["issues"])
        if key not in sources:
            quality["xml"] = "unavailable"
        else:
            for row in observations(record, sources[key], by_id[key], quality):
                if not selected_observation(row, quantities, selection):
                    continue
                if offset <= n < offset + limit:
                    writer.writerow([key, record["task_id"], *row])
                n += 1
        if quality:
            issues[key] = quality

    def finish():
        content = output.getvalue()
        return dict(
            issues=issues,
            offset=offset,
            total=n,
            next_offset=offset + limit if n > offset + limit else None,
            csv=content,
            sha256=hashlib.sha256(content.encode()).hexdigest(),
            polarization=opt.get("polarization"),
            response=opt.get("response"),
            **({"selection": selection} if selection else {}),
            projection_convention="Raw scalar weights on requested ion and orbital. Completeness and orthogonality are not established.",
            bond_convention="Raw COHP negative bonding, COOP positive bonding. Integral columns use native lower boundary.",
            absorption_scope="Bulk, nonmagnetic, transverse principal polarization only",
            training_ready=False,
        )

    return consume, finish
