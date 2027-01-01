"""Source-bound printed spectra. Track configurations only as candidate assignments."""

import json
import math
import re
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from typing import Any

from scipy.constants import Boltzmann, h, physical_constants
from scipy.special import logsumexp

from .molecular_analysis import (
    EV_NM,
    VERSION,
    WAVENUMBER_EV,
    check_uv_scale,
    default_spectrum_bounds,
    finite,
    identity,
    result_document,
    spectrum,
)
from .molecular_log_evidence import GAUSSIAN_FREQUENCY

N = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
ORCA_ABSORPTION = r"(?m)^[ \t]*ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS[ \t]*\r?$"


def num(s: str) -> float:
    value = float(s.replace("D", "E").replace("d", "e"))
    if not finite(value):
        raise ValueError("nonfinite_spectral_quantity")
    return value


def magnetic(text, s, gaussian, *, sites=None):
    if s["kind"] == "epr":
        freq = s["microwave_ghz"]
        matches = re.findall(rf"(?im)^\s*(?:g_iso\s*=|g\(tot\)[^\n]*?\biso\s*=)\s*({N})", text)
        if len(matches) != 1 or not finite(freq) or freq <= 0 or num(matches[0]) <= 0:
            raise ValueError("single_printed_g_iso_and_positive_microwave_ghz_required")
        g = num(matches[0])
        properties = {}
        couplings = orca_hyperfine(text) if not gaussian else []
        if couplings:
            properties["hyperfine_couplings"] = couplings
        pattern = rf"(?im)^[ \t]*(?:g\(tot\)|g principal values\s*[:=])\s+({N})\s+({N})\s+({N})"
        tensors = re.findall(pattern, text)
        principal = None
        if len(tensors) > 1 or ("directions" in s and len(tensors) != 1):
            raise ValueError("unique_principal_g_values_required")
        if tensors:
            principal = list(map(num, tensors[0]))
            if min(principal) <= 0 or abs(sum(principal) / 3 - g) > 0.0005:
                raise ValueError("principal_g_trace_mismatch")
        if "directions" in s and principal is not None:
            lines = []
            for d in s["directions"]:
                if (
                    len(d) != 3
                    or not all(finite(v) for v in d)
                    or not math.isclose(math.hypot(*d), 1, abs_tol=1e-6)
                ):
                    raise ValueError("unit_direction_in_principal_frame_required")
                geff = math.hypot(*(a * b for a, b in zip(principal, d, strict=True)))
                lines.append(
                    dict(
                        g_iso=g,
                        g_principal=principal,
                        direction=d,
                        g_effective=geff,
                        microwave_ghz=freq,
                        x=h * freq * 1e12 / (physical_constants["Bohr magneton"][0] * geff),
                        model="principal frame, Zeeman only",
                        **properties,
                    )
                )
            return lines
        return [
            dict(
                g_iso=g,
                **({"g_principal": principal} if principal is not None else {}),
                microwave_ghz=freq,
                x=h * freq * 1e12 / (physical_constants["Bohr magneton"][0] * g),
                model="isotropic resonance without hyperfine",
                **properties,
            )
        ]
    if (
        not s["reference_name"].strip()
        or not finite(s["reference_ppm"])
        or any(s["reference_" + k].casefold() != s[k].casefold() for k in ("method", "basis"))
    ):
        raise ValueError("incompatible_nmr_reference")
    return [
        {**site, "reference_ppm": s["reference_ppm"], "x": s["reference_ppm"] - site["shielding_ppm"]}
        for site in (sites if sites is not None else _shieldings(text, s["element"], gaussian))
    ]


def _shieldings(text: str, element: str, gaussian: bool) -> list[dict[str, Any]]:
    """Read the unreferenced sites once, including for a separately calculated standard."""
    if gaussian:
        records = re.findall(
            rf"(?m)^[ \t]*(\d+)[ \t]+([A-Z][a-z]?)[ \t]+Isotropic[ \t]*=[ \t]*({N})"
            rf"(?:[ \t]+Anisotropy[ \t]*=[ \t]*({N}))?",
            text,
        )
    else:
        summary = re.split(r"(?im)^[ \t]*CHEMICAL SHIELDING SUMMARY[ \t]*\(ppm\)[ \t\r]*$", text)
        if len(summary) != 2:
            raise ValueError("single_orca_shielding_summary_required")
        header = re.match(
            r"\s*(?:-+\s+)?Nucleus[ \t]+Element[ \t]+Isotropic[ \t]+Anisotropy[ \t\r]*\n"
            r"(?:[ \t-]+\r?\n)?",
            summary[1], re.I,
        )
        if header is None:
            raise ValueError("unverified_orca_shielding_columns")
        block = re.split(r"\r?\n[ \t]*\r?\n", summary[1][header.end():], maxsplit=1)[0]
        records = re.findall(
            rf"(?m)^[ \t]*(\d+)[ \t]+([A-Z][a-z]?)[ \t]+({N})[ \t]+({N})[ \t]*\r?$",
            block,
        )
        if len(records) != len(re.findall(r"(?m)^[ \t]*\d+\b", block)):
            raise ValueError("unverified_orca_shielding_row")
    lines: list[dict[str, Any]] = [
        dict(
            element=el,
            atom_index=int(i) - int(gaussian),
            shielding_ppm=num(v),
            **({"shielding_anisotropy_ppm": num(a)} if a else {}),
        )
        for i, el, v, a in records
        if el == element
    ]
    if not lines or len({r["atom_index"] for r in lines}) != len(lines):
        raise ValueError("missing_or_repeated_shielding_sites")
    if gaussian:
        sites = {line["atom_index"]: line for line in lines}
        for block in re.split(r"(?m)(?=^[ \t]*\d+[ \t]+[A-Z][a-z]?[ \t]+Isotropic\s*=)", text):
            match = re.match(r"\s*(\d+)\s+[A-Z][a-z]?\s+Isotropic", block)
            if not match or (site := sites.get(int(match[1]) - 1)) is None:
                continue
            tensor = re.search(
                rf"(?m)^[ \t]*Eigenvalues:\s*({N})\s+({N})\s+({N})[ \t]*$",
                "\n".join(block.splitlines()[:6]),
            )
            if tensor:
                values = list(map(num, tensor.groups()))
                if not math.isclose(sum(values) / 3, site["shielding_ppm"], abs_tol=0.001):
                    raise ValueError("shielding_trace_mismatch")
                site["shielding_principal_ppm"] = values
    return lines


def orca_hyperfine(text):
    """ORCA's per-nucleus total, in the units declared by the local HFC heading."""
    nuclei = list(re.finditer(r"(?im)^[ \t]*Nucleus[ \t]+(\d+)([A-Z][a-z]?)[ \t]*:[^\r\n]*", text))
    heading = re.compile(r"(?im)^[ \t]*Raw HFC matrix \(all values in (MHz)\):[ \t\r]*$")
    total = re.compile(
        rf"(?im)^[ \t]*A\(Tot\)[ \t]+({N})[ \t]+({N})[ \t]+({N})[ \t]+A\(iso\)[ \t]*=[ \t]*({N})[ \t\r]*$"
    )
    couplings = []
    for index, nucleus in enumerate(nuclei):
        end = nuclei[index + 1].start() if index + 1 < len(nuclei) else len(text)
        if (units := heading.search(text, nucleus.end(), end)) is None:
            continue
        rows = list(total.finditer(text, units.end(), end))
        if len(rows) != 1:
            raise ValueError("unique_orca_hyperfine_total_required")
        a, b, c, iso = map(num, rows[0].groups())
        if not math.isclose((a + b + c) / 3, iso, rel_tol=0, abs_tol=1e-3):
            raise ValueError("orca_hyperfine_trace_mismatch")
        couplings.append(dict(printed_nucleus=int(nucleus[1]), element=nucleus[2],
                              value=iso, principal=[a, b, c], unit="MHz"))
    if len({row["printed_nucleus"] for row in couplings}) != len(couplings):
        raise ValueError("repeated_orca_hyperfine_nucleus")
    return couplings


def compare_magnetic(lines: list[dict[str, Any]], s: dict[str, Any]) -> None:
    nmr = s["kind"] == "nmr"
    if not s["experimental"]:
        raise ValueError("experimental_data_required")
    for ref in s["experimental"]:
        if (
            ref["unit"] != ("ppm" if nmr else "mT")
            or not finite(ref["value"])
            or not ref["source"].strip()
        ):
            raise ValueError("invalid_experimental_reference")
        if nmr:
            if type(ref.get("atom_index")) is not int or ref["atom_index"] < 0:
                raise ValueError("experimental_assignment_mismatch")
            if ref.get("isotope") != s.get("isotope"):
                raise ValueError("experimental_nmr_isotope_mismatch")
            matches = [
                v
                for v in lines
                if v["atom_index"] == ref["atom_index"]
                and v["element"] == ref["element"]
                and ref["reference_name"] == s["reference_name"]
            ]
        else:
            matches = [
                v
                for v in lines
                if v.get("direction") == ref.get("direction")
                and ref["microwave_ghz"] == v["microwave_ghz"]
            ]
        if len(matches) != 1 or "experimental" in matches[0]:
            raise ValueError("experimental_assignment_mismatch")
        line = matches[0]
        line.update(experimental=ref, residual=line["x"] - ref["value"])



def _orca_components(text: str, rows: list[dict[str, Any]], tokens: dict[int, str]) -> None:
    """Keep raw printed weights and c values, not the wavefunction adapter's normalized amplitudes."""
    if not tokens or not re.search(r"(?im)^\s*STATE\s+\d+:\s*E=", text):
        return
    from ._ester.orbitals import OrbitalError
    from ._ester.orca_excitation import parse_orca_output, rounding

    # The optional wavefunction adapter is untyped. Its parser returns all states and the final batch.
    parse_states: Callable[[str], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = parse_orca_output
    half_unit: Callable[[str], float] = rounding
    try:
        states, selected = parse_states(text)
    except OrbitalError as exc:
        for row in rows:
            row["component_status"] = exc.code
        return
    for row in rows:
        state_id = row["root"]
        matches = [state for state in selected if state["index"] == state_id]
        spin = re.match(r"-(\d+)", row.get("symmetry") or "")
        if (len(states) != len(selected) or len(matches) != 1 or not spin
                or not re.fullmatch(r"0-\d+\S*", row["initial_state"])
                or matches[0].get("multiplicity") != int(spin[1])):
            row["component_status"] = "state_not_uniquely_assigned"
            continue
        state = matches[0]
        # Account for the precision actually printed in each of the two eV columns.
        if abs(state["energyEv"] - row["energy_ev"]) > half_unit(state["energyToken"]) + half_unit(tokens[state_id]):
            row["component_status"] = "state_energy_mismatch"
            continue
        if state["weights"]:
            row["orbital_components"] = [{
                "from_orbital": str(w["fromIndex"]) + w["fromSpin"], "direction": "->",
                "to_orbital": str(w["toIndex"]) + w["toSpin"], "sample_line": w["sourceLine"],
                "printed_weight": w["weight"], "coefficient": w["amplitude"],
            } for w in state["weights"]]


def _orca_transitions(text):
    tables = re.split(ORCA_ABSORPTION, text)
    if len(tables) != 2:
        raise ValueError("single_electric_dipole_table_required")
    block = re.split(r"\r?\n[ \t]*\r?\n", tables[1].strip(), maxsplit=1)[0]
    lines = block.splitlines()
    header = next((i for i, line in enumerate(lines) if re.search(r"\bfosc\b", line, re.I)), -1)
    if header < 0 or header + 1 == len(lines):
        raise ValueError("unverified_absorption_columns")
    labels, units = (line.strip().lower() for line in lines[header : header + 2])
    modern = re.match(r"transition\s+energy\s+energy\s+wavelength\s+fosc\b", labels)
    if modern:
        units_pattern = r"\(ev\)\s+\(cm-1\)\s+\(nm\)"
    elif re.match(r"state\s+energy\s+wavelength\s+fosc\b", labels):
        units_pattern = r"\(cm-1\)\s+\(nm\)"
    else:
        raise ValueError("unverified_absorption_columns")
    if not re.match(units_pattern + r"(?:\s|$)", units):
        raise ValueError("unverified_absorption_columns")

    legacy_row = re.compile(rf"\s*(\d+)\s+({N})\s+({N})\s+({N})(?=\s|$)")
    modern_row = re.compile(rf"\s*(\S+)\s*->\s*(\d+)(\S*)\s+({N})\s+({N})\s+({N})\s+({N})(?=\s|$)")
    rows = []
    energy_tokens = {}
    for line in lines[header + 2 :]:
        if re.fullmatch(r"\s*-+\s*", line):
            continue
        if modern and (match := modern_row.match(line)):
            initial, root, symmetry, ev, wavenumber, nm, intensity = match.groups()
            energy = num(ev)
            energy_tokens[int(root)] = ev
            if abs(energy - num(wavenumber) * WAVENUMBER_EV) >= 0.002:
                raise ValueError("inconsistent_orca_transition_energy_columns")
            rows.append(
                dict(
                    root=int(root),
                    initial_state=initial,
                    symmetry=symmetry or None,
                    energy_ev=energy,
                    printed_wavenumber_cm1=num(wavenumber),
                    wavelength_nm=num(nm),
                    f=num(intensity),
                )
            )
        elif not modern and (match := legacy_row.match(line)):
            root, wavenumber, nm, intensity = match.groups()
            rows.append(
                dict(
                    root=int(root),
                    energy_ev=num(wavenumber) * WAVENUMBER_EV,
                    printed_wavenumber_cm1=num(wavenumber),
                    wavelength_nm=num(nm),
                    f=num(intensity),
                )
            )
        else:
            if not modern and (forbidden := re.fullmatch(
                rf"\s*(\d+)\s+({N})\s+({N})\s+spin[ -]forbidden(?:\s*\(mult\s*=\s*([1-9]\d*)\))?\s*",
                line, re.I,
            )):
                root, wavenumber, nm, multiplicity = forbidden.groups()
                rows.append(
                    dict(
                        root=int(root),
                        energy_ev=num(wavenumber) * WAVENUMBER_EV,
                        printed_wavenumber_cm1=num(wavenumber),
                        wavelength_nm=num(nm),
                        f=0.0,
                        strength_evidence="printed_spin_forbidden",
                        **({"multiplicity": int(multiplicity)} if multiplicity else {}),
                    )
                )
            else:
                raise ValueError("unverified_orca_transition_row")
    _orca_components(tables[0], rows, energy_tokens)
    return rows


def transitions(text, gaussian):
    rows: list[dict[str, Any]] = []
    if gaussian:
        pattern = rf"(?m)^\s*Excited State\s+(\d+):\s+(\S+)\s+({N})\s+eV\s+({N})\s+nm\s+f=\s*({N})"
        configuration = re.compile(rf"[ \t]*(\d+[AB]?)[ \t]*(->|<-)[ \t]*(\d+[AB]?)[ \t]+({N})")
        for hit in re.finditer(pattern, text):
            root, sym, e, nm, f = hit.groups()
            configs = []
            components = []
            newline = text.find("\n", hit.end())
            while newline >= 0 and (m := configuration.match(text, newline + 1)):
                value = num(m[4])
                components.append(dict(from_orbital=m[1], direction=m[2], to_orbital=m[3],
                                       coefficient=value, sample_line=text.count("\n", 0, newline) + 2))
                if m[2] == "->":
                    configs.append((abs(value), m[1] + "->" + m[3]))
                newline = text.find("\n", m.end())
            configs.sort(reverse=True)
            dominant = (
                configs[0][1]
                if configs and (len(configs) == 1 or configs[0][0] > configs[1][0])
                else None
            )
            rows.append(
                dict(
                    root=int(root),
                    symmetry=sym,
                    configuration=dominant,
                    **({"orbital_components": components} if components else {}),
                    energy_ev=num(e),
                    wavelength_nm=num(nm),
                    f=num(f),
                )
            )
    else:
        rows = _orca_transitions(text)
    if (
        len({r["root"] for r in rows}) != len(rows)
        or len({r.get("initial_state") for r in rows}) > 1
        or any(
            r["energy_ev"] <= 0
            or r["f"] < 0
            or abs(EV_NM / r["energy_ev"] - r["wavelength_nm"]) > 0.6
            for r in rows
        )
    ):
        raise ValueError("ambiguous_roots_or_inconsistent_spectral_quantities")
    return rows


def _gaussian_frequency_row(line):
    tokens = line.split()
    if not tokens or any(re.fullmatch(N, token) is None for token in tokens):
        raise ValueError("frequency_values_invalid_or_nonfinite")
    return list(map(num, tokens))


def vibrational(text, printed, kind, gaussian):
    key = "vibirs" if kind == "ir" else "vibramans"
    if gaussian:
        freqs, values = [], []
        for group in re.split(rf"(?m)^[ \t]*{GAUSSIAN_FREQUENCY.pattern}[ \t]*", text)[1:]:
            fs = _gaussian_frequency_row(group.partition("\n")[0])
            label = r"IR Inten" if kind == "ir" else r"Raman Activ"
            line = re.search(rf"(?m)^[ \t]*{label}\s+--[ \t]*(.+)$", group)
            vals = list(map(num, line[1].split())) if line else []
            if len(vals) != len(fs):
                raise ValueError("incomplete_mode_intensities")
            freqs.extend(fs)
            values.extend(vals)
        return {"vibfreqs": freqs, key: values}
    if printed.get("vibration_table_count", 1) != 1:
        raise ValueError("ambiguous_orca_vibration_blocks")
    if kind == "ir":
        if printed.get("reason") == "orca_ir_reports_transition_moment_squared":
            raise ValueError(printed["reason"])
        return printed
    headings = list(re.finditer(r"(?im)^[ \t]*RAMAN SPECTRUM[ \t\r]*$", text))
    if len(headings) != 1:
        raise ValueError("raman_activity_columns_missing")
    tail = text[headings[0].end():]
    header = re.match(
        r"\s*(?:-+\s+)?Mode[ \t]+freq[ \t]+\(cm(?:\*\*|\^)?-1\)"
        r"[ \t]+Activity[ \t]+Depolarization[ \t\r]*\n(?:[ \t-]+\r?\n)?",
        tail, re.I,
    )
    if header is None:
        raise ValueError("raman_activity_columns_missing")
    block = re.split(r"\r?\n[ \t]*\r?\n", tail[header.end():], maxsplit=1)[0]
    modes = {r["mode_index"]: r["frequency_cm1"] for r in printed["modes"]}
    ids = []
    values = []
    depolarizations = []
    table_rows = re.findall(
        rf"(?m)^[ \t]*(\d+):[ \t]*({N})[ \t]+({N})[ \t]+({N})[ \t\r]*$", block,
    )
    if len(table_rows) != len(re.findall(r"(?m)^[ \t]*\d+:", block)):
        raise ValueError("unverified_orca_raman_row")
    for i, v, a, d in table_rows:
        mode = int(i)
        if mode not in modes or mode in ids or abs(modes[mode] - num(v)) > 0.1:
            raise ValueError("raman_mode_mismatch")
        ratio = num(d)
        if not 0 <= ratio <= 0.75 + 1e-6:
            raise ValueError("invalid_orca_raman_depolarization")
        ids.append(mode)
        values.append(num(a))
        depolarizations.append(ratio)
    return {"mode_indices": ids, "vibfreqs": [modes[i] for i in ids], key: values,
            "raman_depolarizations": depolarizations}


def select_sample(
    text: str, segment: dict[str, Any], s: dict[str, Any], kind: str,
) -> tuple[str, dict[str, Any]]:
    gaussian = s["engine"] == "gaussian"
    step = r"^[ \t]*SCF Done:" if gaussian else r"^[ \t]*FINAL SINGLE POINT ENERGY"
    markers = {
        "ir": GAUSSIAN_FREQUENCY.pattern if gaussian else "VIBRATIONAL FREQUENCIES",
        "raman": GAUSSIAN_FREQUENCY.pattern if gaussian else "VIBRATIONAL FREQUENCIES",
        "uv_vis": r"Excited State\s+\d+:" if gaussian else ORCA_ABSORPTION,
        "nmr": r"Isotropic\s*=" if gaussian else "CHEMICAL SHIELDING SUMMARY",
        "epr": r"g_iso\s*=" if gaussian else r"g\(tot\)",
    }
    pattern = re.compile(markers[kind], re.I)
    if not pattern.search(text):
        raise ValueError("spectral_sample_unavailable")
    bounds = sorted({0, *(m.start() for m in re.finditer(step, text, re.M)), len(text)})
    samples = [(a, b) for a, b in pairwise(bounds) if pattern.search(text, a, b)]
    selected = s.get("sample_index", len(samples) - 1)
    if type(selected) is not int or not 0 <= selected < len(samples):
        raise ValueError("spectral_sample_unavailable")
    a, b = samples[selected]
    first = segment.get("start_line", 1) + text.count("\n", 0, a)
    return text[a:b], dict(
        sample_index=selected,
        sample_count=len(samples),
        sample_start_line=first,
        sample_end_line=first + len(text[a:b].splitlines()) - 1,
        historical_segment=segment["segment_index"] + 1 < segment["segment_count"],
    )


def printed_summary(segment, source, engine, printed, geometry_reader, *, observations=None):
    """Keep the observations tied to a single normally terminated segment."""
    gaussian = engine == "gaussian"
    result = {}
    try:
        geometry_text = segment if observations is None else observations.geometry_text()
        geometry = geometry_reader(geometry_text, "observation")
        numbers, coordinates = geometry["frames"][-1]
        if not numbers or len(numbers) != len(coordinates) or not all(
            len(row) == 3 and all(finite(v) for v in row) for row in coordinates
        ):
            raise ValueError("invalid_final_printed_coordinates")
        result["geometry"] = dict(
            status="available", atomnos=numbers, coordinates_angstrom=coordinates,
            state=geometry["state"], source="last_printed_frame", atom_count=len(numbers),
        )
        if "isotope_masses_amu" in geometry:
            result["geometry"]["isotope_masses_amu"] = geometry["isotope_masses_amu"]
    except (ValueError, KeyError, IndexError) as exc:
        result["geometry"] = dict(status="unavailable", reason=str(exc) or "no_printed_frame")

    try:
        if observations is None:
            text, scope = select_sample(segment, source, {"engine": engine}, "ir")
        else:
            text, scope = observations.vibration_text(), observations.sample_scope()
        if not gaussian and (
            scope["sample_count"] != 1 or printed.get("vibration_table_count", 1) != 1
        ):
            raise ValueError("ambiguous_orca_vibration_blocks")
        if gaussian:
            frequencies = [
                value for line in re.findall(rf"(?m)^[ \t]*{GAUSSIAN_FREQUENCY.pattern}(.*)$", text)
                for value in _gaussian_frequency_row(line)
            ]
        else:
            frequencies = printed.get("vibfreqs", [])
        if not frequencies or not all(finite(v) for v in frequencies):
            raise ValueError("printed_frequencies_missing")
        vibration = dict(
            status="available",
            frequencies_cm1=frequencies,
            frequency_count=len(frequencies),
            imaginary_count=sum(v < 0 for v in frequencies),
            line_scope="reviewed_segment",
            **scope,
        )
        vibration.pop("historical_segment", None)
        if not gaussian:
            vibration["mode_indices"] = printed["mode_indices"]
        try:
            data = vibrational(text, printed, "ir", gaussian)
            strengths = data.get("vibirs", [])
            if len(strengths) != len(frequencies) or not all(finite(v) and v >= 0 for v in strengths):
                raise ValueError(data.get("reason") or "incomplete_mode_intensities")
            vibration["ir_intensities_km_mol"] = strengths
        except ValueError as exc:
            vibration["ir_reason"] = str(exc)
        result["vibrations"] = vibration
    except (ValueError, KeyError, IndexError) as exc:
        result["vibrations"] = dict(status="unavailable", reason=str(exc))
    return result



def _absorbance(
    spec: dict[str, Any],
    rows: list[dict[str, Any]],
    source: Callable[[str], tuple[bytes, str]],
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare shapes only: absorbance is a sampled ordinate, not a density or stick strength."""
    import csv
    import io

    if not rows or any(r.get("status") != "available" for r in rows):
        raise ValueError("absorbance_requires_available_calculations")
    kind, axis = rows[0]["kind"], rows[0]["x_unit"]
    if kind not in ("ir", "uv_vis") or any(
        r["kind"] != kind or r["x_unit"] != axis or not any(p["y"] > 0 for p in r["points"])
        for r in rows
    ):
        raise ValueError("absorbance_requires_common_ir_or_uv_axis_and_nonzero_signals")
    if kind == "uv_vis" and any(
        not r["parameters"]["normalize"] or r["parameters"].get("wavelength_density") for r in rows
    ):
        raise ValueError("absorbance_requires_normalized_uv_curves_on_common_non_density_axis")
    if not isinstance(spec, dict):
        raise ValueError("experimental_trace_source_required")
    if set(spec) == {"from_archive"} and spec["from_archive"] is True:
        if not previous or previous.get("status") != "available":
            raise ValueError("archived_absorbance_unavailable")
        original = previous["source"]
        raw = previous["readings"]
        if previous["reading_id"] != identity([original, raw]):
            raise ValueError("archived_absorbance_reading_mismatch")
    else:
        if not {"path", "label"} <= spec.keys() or spec.keys() - {
            "path",
            "expected_sha256",
            "label",
        }:
            raise ValueError("experimental_trace_path_and_label_required")
        payload, digest = source(spec["path"])
        if spec.get("expected_sha256", digest) != digest:
            raise ValueError("experimental_trace_revision_mismatch")
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
        header = next(reader, [])
        units = {"wavenumber_cm1": "cm^-1"} if kind == "ir" else {"wavelength_nm": "nm", "energy_ev": "eV"}
        if len(header) != 2 or header[0] not in units or header[1] != "absorbance":
            raise ValueError("absorbance_csv_axis_or_ordinate_mismatch")
        original = dict(
            path=spec["path"],
            sha256=digest,
            label=spec["label"],
            x_unit=units[header[0]],
            y_unit="absorbance",
        )
        raw = []
        for i, fields in enumerate(reader, 2):
            if len(fields) != 2:
                raise ValueError("two_absorbance_columns_required")
            raw.append(dict(row=i, x=num(fields[0]), absorbance=num(fields[1])))
    if (
        original["x_unit"] not in (("cm^-1",) if kind == "ir" else ("nm", "eV"))
        or original["y_unit"] != "absorbance"
        or not isinstance(original["label"], str)
        or not original["label"].strip()
        or not original["path"]
        or not original["sha256"]
        or not isinstance(raw, list)
        or len(raw) < 2
        or any(
            not finite(p["x"]) or p["x"] <= 0 or not finite(p["absorbance"]) or p["row"] != i
            for i, p in enumerate(raw, 2)
        )
    ):
        raise ValueError("invalid_experimental_absorbance_trace")
    ascending = raw[0]["x"] < raw[-1]["x"]
    if any(a["x"] == b["x"] or (a["x"] < b["x"]) != ascending for a, b in pairwise(raw)):
        raise ValueError("absorbance_axis_requires_one_monotonic_scan")
    maximum = max(p["absorbance"] for p in raw)
    if maximum <= 0:
        raise ValueError("positive_absorbance_maximum_required")
    points = [
        dict(
            point_id=str(p["row"]),
            x=p["x"] if axis == original["x_unit"] else EV_NM / p["x"],
            y=p["absorbance"] / maximum,
        )
        for p in raw
    ]
    if any(not finite(p["x"]) or not finite(p["y"]) for p in points):
        raise ValueError("nonfinite_absorbance_projection")
    lo, hi = sorted((points[0]["x"], points[-1]["x"]))
    if any(
        max(lo, r["points"][0]["x"]) >= min(hi, r["points"][-1]["x"]) for r in rows
    ):
        raise ValueError("experimental_trace_does_not_overlap_calculation")
    return dict(
        status="available",
        source=original,
        readings=raw,
        reading_id=identity([original, raw]),
        points=points,
        x_unit=axis,
        y_unit="relative",
        normalization_divisor=maximum,
        convention="each_trace_divided_by_own_sampled_maximum_no_baseline_or_jacobian",
        scope="shape_only_not_absolute_intensity_or_assignment",
    )


def attach_absorbance(
    report: dict[str, Any],
    spec: dict[str, Any],
    source: Callable[[str], tuple[bytes, str]],
    previous: dict[str, Any] | None = None,
) -> None:
    """Keep valid calculations even when a requested experimental reference is unavailable."""
    import csv

    try:
        if report["weighted"]:
            groups = report["weighted"]
            if (spec.get("normalize_after_weighting") is not True
                    or any(g.get("status") != "available" or g["kind"] != "ir" for g in groups)):
                raise ValueError("weighted_absorbance_requires_ir_and_normalize_after_weighting")
            options = {k: v for k, v in spec.items() if k != "normalize_after_weighting"}
            trace = _absorbance(options, groups, source)
            # Never normalize individual conformers: this would change their
            # relative contributions to the physical spectrum.
            trace["weighted_maxima"] = [max(p["y"] for p in group["points"]) for group in groups]
        else:
            if any(r.get("kind") == "ir" and not r.get("parameters", {}).get("normalize")
                   for r in report["rows"]):
                raise ValueError("absorbance_requires_normalized_ir_curves")
            trace = _absorbance(spec, report["rows"], source, previous)
        if spec.get("from_archive") is True:
            trace.update(reading_origin="archived_readings", archive_source=report["archive_source"])
        else:
            trace["reading_origin"] = "csv_snapshot"
    except (
        OSError,
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        AttributeError,
        csv.Error,
        OverflowError,
    ) as exc:
        trace = {"status": "blocked", "reason": str(exc), "request": spec}
    report["experimental_trace"] = trace
    report["analysis_id"] = identity([report["analysis_id"], trace])


def archived_uv(
    report: dict[str, Any], path: str, digest: str, selection: dict[str, Any],
) -> dict[str, Any]:
    """Rebroaden selected printed lines, never resample a displayed or normalized curve."""
    if (not isinstance(report, dict) or report.get("schema_version") != "molecular.spectra.v1"
            or selection.get("expected_sha256") != digest):
        raise ValueError("pinned_spectra_batch_required")
    options = {k: v for k, v in selection.items() if k not in ("expected_sha256", "cases", "comparisons")}
    if ("fwhm" not in options or "axis" not in options
            or options.keys() - {"fwhm", "axis", "peak_shape", "samples", "bounds", "normalize", "wavelength_density"}):
        raise ValueError("explicit_uv_axis_and_fwhm_ev_required")
    chosen = selection.get("cases")
    if (not isinstance(chosen, list) or not chosen or any(type(i) is not int or i < 0 for i in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("explicit_distinct_uv_case_ids_required")
    origin = {"path": path, "sha256": digest, "analysis_id": report["analysis_id"]}
    rows: list[dict[str, Any]] = []
    for case in chosen:
        candidates = [r for r in report["rows"] if r["case"] == case]
        if len(candidates) != 1:
            raise ValueError("unique_archived_uv_case_required")
        old = candidates[0]
        if (old["status"] != "available" or old["kind"] != "uv_vis" or old["parameters"]["kind"] != "uv_vis"
                or not old["sticks"] or old.get("omitted") or old["x_unit"] not in ("eV", "nm")
                or not old.get("sha256") or not old.get("path")):
            raise ValueError("complete_archived_uv_transitions_required")
        if (not isinstance(old.get("source"), dict) or old["parameters"]["axis"] != old["x_unit"]
                or any(old["source"].get(k) != old.get(k) for k in ("path", "sha256", "segment", "sample_index", "reader"))):
            raise ValueError("archived_uv_source_mismatch")
        lines = old["sticks"]
        roots = set()
        for j, line in enumerate(lines):
            ev, strength = line["energy_ev"], line["f"]
            if (not finite(ev) or ev <= 0 or not finite(strength) or strength < 0
                    or line["weight"] != strength or line["index"] != j
                    or type(line.get("root")) is not int or line["root"] in roots
                    or not math.isclose(line["x"], ev if old["x_unit"] == "eV" else EV_NM / ev, rel_tol=1e-12)):
                raise ValueError("archived_uv_line_identity_mismatch")
            if (not finite(line["wavelength_nm"]) or abs(EV_NM / ev - line["wavelength_nm"]) > 0.6
                    or not finite(line["energy_cm1"]) or abs(line["energy_cm1"] * WAVENUMBER_EV - ev) >= 0.002
                    or line.get("printed_wavenumber_cm1", line["energy_cm1"]) != line["energy_cm1"]):
                raise ValueError("archived_uv_energy_columns_mismatch")
            roots.add(line["root"])
        binding = {**origin, "case": case, "processing_id": old["processing_id"], "parameters": old["parameters"]}
        data = {"etenergies": [s["energy_ev"] / WAVENUMBER_EV for s in lines], "etoscs": [s["f"] for s in lines]}
        curve = spectrum({"data": data, "analysis_id": old["analysis_id"], "engine": old["engine"]},
                         kind="uv_vis", **options)
        # Preserve the printed wavenumber, wavelength and raw oscillator separately from x and y.
        for line, source in zip(curve["sticks"], lines, strict=True):
            line.update({k: v for k, v in source.items() if k != "x"})
            if "orbital_components" not in source:
                line.setdefault("component_status", "not_recorded_in_archive")
            if source.get("previous_case") not in chosen:
                line.pop("previous_candidate_root", None)
                line.pop("previous_case", None)
        curve["processing_id"] = identity([VERSION, binding, curve["parameters"]])
        current = {**old["request"], "fwhm": options["fwhm"], "options": {k: v for k, v in options.items() if k != "fwhm"}}
        rows.append({**old, **curve, "request": current, "source": old["source"], "archive_source": binding})
    compared = []
    for request in selection.get("comparisons", []):
        left, right = request["left"], request["right"]
        if any(type(x) is not int or x not in chosen for x in (left, right)):
            raise ValueError("comparison_requires_selected_archive_cases")
        result = compare_sticks({**request, "left": chosen.index(left), "right": chosen.index(right)}, rows)
        result.update(request=request, left=left, right=right)
        compared.append(result)
    return dict(
        schema_version="molecular.spectra.v1", parsed_segments=0, processed_spectra=len(rows),
        detail="full", rows=rows, comparisons=compared, weighted=[], scientifically_qualified=False,
        archive_source=origin, analysis_id=identity([origin, rows, compared]),
    )


def compare_sticks(request: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare explicitly assigned lines in the physical axis reported by both spectra."""
    result: dict[str, Any] = {"request": request, "status": "blocked"}
    try:
        left, right = request["left"], request["right"]
        if (
            type(left) is not int
            or type(right) is not int
            or left == right
            or not 0 <= left < len(rows)
            or not 0 <= right < len(rows)
        ):
            raise ValueError("two_distinct_spectra_required")
        a, b = rows[left], rows[right]
        if any(row["status"] != "available" for row in (a, b)):
            raise ValueError("both_spectra_must_be_available")
        if any(a[field] != b[field] for field in ("kind", "x_unit")):
            raise ValueError("spectral_kind_or_axis_mismatch")
        evidence = request["assignment_evidence"]
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("spectral_assignment_evidence_required")
        pairs = request.get("pairs")
        if "root_pairs" in request or "atom_pairs" in request:
            if "atom_pairs" in request:
                if a["kind"] != "nmr" or "pairs" in request or "root_pairs" in request:
                    raise ValueError("choose_nmr_atom_pairs_or_stick_indices")
                isotope = a["request"].get("isotope")
                if not isinstance(isotope, str) or not re.fullmatch(
                    r"[1-9]\d{0,2}" + re.escape(a["request"]["element"]), isotope
                ):
                    raise ValueError("matching_declared_nmr_isotope_required")
                selector, field = "atom_pairs", "atom_index"
                reason = "two_available_zero_based_nmr_atoms_required"
            else:
                if a["kind"] != "uv_vis" or "pairs" in request:
                    raise ValueError("choose_printed_uv_roots_or_stick_indices")
                selector, field = "root_pairs", "root"
                reason = "two_available_printed_uv_roots_required"
            maps = [{s[field]: s["index"] for s in row["sticks"]} for row in (a, b)]
            pairs = []
            for pair in request[selector]:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2 or any(
                    type(x) is not int or x < 0 or x not in d for x, d in zip(pair, maps, strict=True)
                ):
                    raise ValueError(reason)
                pairs.append([maps[0][pair[0]], maps[1][pair[1]]])
        if not pairs:
            raise ValueError("spectral_line_pairs_required")
        limit = request.get("max_abs_delta")
        if limit is not None and (not finite(limit) or limit < 0):
            raise ValueError("spectral_shift_limit_invalid")
        references = [{s["index"]: s for s in row["sticks"]} for row in (a, b)]
        seen = (set(), set())
        lines = []
        for pair in pairs:
            if len(pair) != 2 or any(type(index) is not int for index in pair):
                raise ValueError("two_integer_stick_indices_required")
            i, j = pair
            if i in seen[0] or j in seen[1]:
                raise ValueError("spectral_line_pairs_must_be_one_to_one")
            if i not in references[0] or j not in references[1]:
                raise ValueError("spectral_stick_unavailable")
            seen[0].add(i)
            seen[1].add(j)
            source, target = references[0][i], references[1][j]
            if a["kind"] == "nmr" and (
                source["element"] != target["element"]
                or a["request"]["reference_name"] != b["request"]["reference_name"]
                or a["request"].get("isotope") != b["request"].get("isotope")
            ):
                raise ValueError("nmr_element_or_reference_mismatch")
            if a["kind"] == "epr" and any(
                source.get(field) != target.get(field) for field in ("microwave_ghz", "direction")
            ):
                raise ValueError("epr_frequency_or_direction_mismatch")
            delta = target["x"] - source["x"]
            differences: dict[str, Any] = {}
            if a["kind"] == "ir":
                # delta_x and its tolerance refer to the displayed axis. Use
                # source sticks, never peak heights on the broadened curves.
                if a["x_unit"] != "cm^-1" or any(r["stick_unit"] != "km/mol" for r in (a, b)):
                    raise ValueError("ir_assignment_requires_wavenumber_and_km_mol")
                differences = dict(
                    left_scale_factor=a["parameters"]["scale_factor"],
                    right_scale_factor=b["parameters"]["scale_factor"],
                    left_frequency_cm1=source["frequency_cm1"], right_frequency_cm1=target["frequency_cm1"],
                    delta_frequency_cm1=target["frequency_cm1"] - source["frequency_cm1"],
                    left_intensity_km_mol=source["weight"], right_intensity_km_mol=target["weight"],
                    delta_intensity_km_mol=target["weight"] - source["weight"],
                )
            if a["kind"] == "nmr":
                # A shared reference name need not mean a shared numeric offset.
                differences = dict(
                    left_atom_index=source["atom_index"], right_atom_index=target["atom_index"],
                    element=source["element"], isotope=a["request"].get("isotope"),
                    left_shielding_ppm=source["shielding_ppm"], right_shielding_ppm=target["shielding_ppm"],
                    left_reference_ppm=source["reference_ppm"], right_reference_ppm=target["reference_ppm"],
                    delta_shielding_ppm=target["shielding_ppm"] - source["shielding_ppm"],
                    delta_reference_ppm=target["reference_ppm"] - source["reference_ppm"],
                    delta_chemical_shift_ppm=delta,
                )
            if a["kind"] == "uv_vis":
                differences = dict(
                    left_root=source["root"], right_root=target["root"],
                    delta_energy_ev=target["energy_ev"] - source["energy_ev"],
                    delta_calculated_wavelength_nm=EV_NM / target["energy_ev"] - EV_NM / source["energy_ev"],
                    delta_oscillator_strength=target["weight"] - source["weight"],
                )
            lines.append(
                dict(
                    **differences,
                    left_index=i,
                    right_index=j,
                    left_x=source["x"],
                    right_x=target["x"],
                    delta_x=delta,
                    within_limit=limit is None or abs(delta) <= limit,
                )
            )
        result.update(
            status="compared",
            left=left,
            right=right,
            kind=a["kind"],
            x_unit=a["x_unit"],
            source_hashes=[a["sha256"], b["sha256"]],
            processing_ids=[a["processing_id"], b["processing_id"]],
            assignment_evidence=evidence,
            lines=lines,
            unpaired_left=sorted(references[0].keys() - seen[0]),
            unpaired_right=sorted(references[1].keys() - seen[1]),
        )
    except (ValueError, TypeError, KeyError) as exc:
        result["reason"] = str(exc)
    return result



def _parent_optimization(thermal: dict[str, Any]) -> tuple[Any, ...]:
    opt = thermal.get("optimization", {})
    segment = opt.get("segment", {})
    return opt.get("sha256"), segment.get("segment_index"), segment.get("segment_sha256")


def _nmr_origin(row: dict[str, Any]) -> tuple[Any, ...]:
    pin = row.get("nmr_followup", {}).get("optimization_source", {})
    return pin.get("expected_sha256"), pin.get("segment_index"), pin.get("expected_segment_sha256")


def _permutation(order: Any, n: int) -> list[int]:
    if (not isinstance(order, list) or any(type(i) is not int for i in order)
            or sorted(order) != list(range(n))):
        raise ValueError("bijective_nmr_atom_map_required")
    return order


def _mapped_nmr(
    row: dict[str, Any], conf: dict[str, Any], binding: dict[str, Any],
    scene: dict[str, Any] | None, read: Callable[..., Any], reader: Callable[..., Any],
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Map each thermal graph atom to a printed NMR atom, never to a line position."""
    followup = row.get("nmr_followup")
    if followup:
        if set(binding) != {"case", "conformer"} or _parent_optimization(conf) != _nmr_origin(row):
            raise ValueError("nmr_followup_requires_same_optimization_segment")
        if [followup["charge"], followup["multiplicity"]] != conf["state"]:
            raise ValueError("nmr_followup_state_mismatch")
        atoms = followup["atomnos"]
        n = len(atoms)
        opt = _permutation(conf["optimization"]["atom_map"], n)  # frequency -> optimization
        freq = _permutation(conf["atom_map"], n)                   # graph -> frequency
        inverse = {j: i for i, j in enumerate(_permutation(followup["atom_map"], n))}
        order = [inverse[opt[f]] for f in freq]
        return order, [atoms[i] for i in order], {
            "mapping_source": "common_optimization", "optimization": conf["optimization"],
            "nmr_followup": followup, "frequency_atom_map": freq,
        }

    from .molecular_irc import _rmsd, check_spin

    spec = row["request"]
    if (scene is None or not (row.get("task_id") or spec.get("expected_sha256") == row["sha256"])
            or set(binding) != {"case", "conformer", "atom_map", "max_rmsd_angstrom"}):
        raise ValueError("external_nmr_requires_pinned_output_graph_to_nmr_map_and_rmsd_limit")
    numbers = scene["atomnos"]
    order = _permutation(binding["atom_map"], len(numbers))
    limit = binding["max_rmsd_angstrom"]
    if not finite(limit) or limit <= 0:
        raise ValueError("positive_nmr_followup_rmsd_required")
    raw, _ = read(row["path"])
    selected = dict(segment_index=row["segment"])
    text, _, _ = reader(row["path"], raw, spectral=True, **selected)
    model = {k: spec[k] for k in ("method", "basis", "environment", "solvation_model") if k in spec}
    _reference_route(text, row["engine"], model)
    record = reader(
        row["path"], raw, **selected, irc_role="single_point",
        summary_level="SCF" if row["engine"] == "gaussian" else "FINAL",
    )
    if list(record["state"]) != conf["state"]:
        raise ValueError("nmr_followup_state_mismatch")
    distances = []
    mapped = []
    for atoms, xyz in record["frames"]:
        if len(atoms) != len(numbers) or [atoms[i] for i in order] != numbers:
            raise ValueError("nmr_followup_atom_order_mismatch")
        mapped = [xyz[i] for i in order]
        distances.append(_rmsd(numbers, scene["frames"][conf["index"]], mapped))
    if not distances or any(not finite(d) or d > limit for d in distances):
        raise ValueError("nmr_followup_geometry_mismatch")
    if any(index != conf["index"] and _rmsd(numbers, other, mapped) <= limit
           for index, other in enumerate(scene["frames"])):
        raise ValueError("external_nmr_conformer_not_unique_at_rmsd_limit")
    return order, numbers, {
        "mapping_source": "explicit_graph_to_nmr", "rmsd_angstrom": max(distances),
        "max_rmsd_angstrom": limit, "spin_check": check_spin(record, spec.get("spin_tolerance")),
    }


def nmr_calibration(row: dict[str, Any]) -> dict[str, Any]:
    """A coincident reference label is not a common calibration."""
    spec = row["request"]
    return {
        **{k: spec.get(k) for k in (
            "method", "basis", "environment", "solvation_model", "element", "isotope",
            "reference_name", "reference_ppm", "reference_method", "reference_basis",
        )},
        **({"reference_environment": spec["reference_environment"]} if "reference_environment" in spec else {}),
        "calculated_reference": row.get("nmr_reference"),
    }


def _fast_nmr(
    request: dict[str, Any], rows: list[dict[str, Any]], read: Callable[..., Any],
    readers: dict[str, Any], panel: dict[str, Any], digest: str,
) -> dict[str, Any]:
    """Fast exchange averages shielding per declared graph site before broadening."""
    from ase.data import chemical_symbols

    from .molecular_reactions import checked_population, ensemble_scene

    if (request["nmr_exchange"] != "fast" or request.keys() - {
        "reaction_path", "reaction_sha256", "species", "case_id", "spectral_case_id", "members",
        "nmr_exchange", "confirm_site_order", "experimental",
    } or request.get("spectral_case_id", request.get("case_id")) != request.get("case_id")):
        raise ValueError("select_fast_nmr_and_one_thermal_case")
    selected: dict[str, Any] = {}
    if panel["schema_version"] == "molecular.cycles.v1":
        cases = [case for case in panel["runs"] if case["id"] == request.get("case_id")]
        if len(cases) != 1:
            raise ValueError("unique_nmr_population_case_required")
        report = cases[0]
        selected["case_id"] = report["id"]
    elif panel["schema_version"] == "molecular.reaction.v1" and "case_id" not in request:
        report = panel
    else:
        raise ValueError("saved_nmr_population_required")
    name = request["species"]
    conformers = checked_population(report, name)
    if "members" in request:
        bindings = request["members"]
    else:
        bindings = []
        for row in rows:
            choices = [c["index"] for c in conformers if _parent_optimization(c) == _nmr_origin(row)]
            if not row.get("nmr_followup") or len(choices) != 1:
                raise ValueError("unique_nmr_followup_or_explicit_mapped_members_required")
            bindings.append({"case": row["case"], "conformer": choices[0]})
    if (not isinstance(bindings, list) or any(
        type(m["case"]) is not int or not 0 <= m["case"] < len(rows)
        or type(m["conformer"]) is not int for m in bindings
    ) or len({m["case"] for m in bindings}) != len(bindings)
            or sorted(m["conformer"] for m in bindings) != list(range(len(conformers)))):
        raise ValueError("each_conformer_requires_one_distinct_spectral_case")
    matches = [rows[m["case"]] for m in bindings]
    if any(r["status"] != "available" or r["kind"] != "nmr" or r["engine"] != report["engine"]
           or r["sample_count"] != 1 or r["parameters"]["normalize"] for r in matches):
        raise ValueError("available_single_sample_unnormalized_nmr_required")
    if len({(r["sha256"], r["segment"]) for r in matches}) != len(matches):
        raise ValueError("distinct_nmr_conformer_outputs_required")
    first = matches[0]
    spec = first["request"]
    calibration = nmr_calibration(first)
    isotope, element = spec.get("isotope"), spec["element"]
    if (not isinstance(isotope, str) or not re.fullmatch(r"[1-9]\d{0,2}" + re.escape(element), isotope)
            or not spec.get("environment")
            or any(spec.get(k) != report["conditions"].get(k) for k in ("environment", "solvation_model"))
            or any(nmr_calibration(r) != calibration or r["route"].casefold() != first["route"].casefold()
                   for r in matches)):
        raise ValueError("common_nmr_isotope_model_environment_and_reference_required")
    if any(r["request"]["fwhm"] != spec["fwhm"] or r["request"].get("options", {}) != spec.get("options", {})
           for r in matches):
        raise ValueError("common_nmr_line_shape_and_grid_settings_required")
    scene = None
    if any("nmr_followup" not in r for r in matches):
        scene = ensemble_scene(panel, request["reaction_path"], digest,
                               dict(expected_sha256=digest, species=name, **selected), read, readers)
    members = []
    sites: dict[int, list[dict[str, Any]]] = {}
    for row, binding in zip(matches, bindings, strict=True):
        conf = conformers[binding["conformer"]]
        order, numbers, evidence = _mapped_nmr(row, conf, binding, scene, read, readers[report["engine"]][1])
        atom_ids = [i for i, z in enumerate(numbers) if chemical_symbols[z] == element]
        if len(atom_ids) > 1 and request.get("confirm_site_order") is not True:
            raise ValueError("confirm_distinct_graph_sites_across_conformers_no_symmetry_inference")
        printed = {line["atom_index"]: line for line in row["sticks"]}
        if not atom_ids or set(printed) != {order[i] for i in atom_ids} or (sites and set(sites) != set(atom_ids)):
            raise ValueError("complete_mapped_nmr_nuclei_required")
        weight = conf["weight"]
        members.append(dict(
            **{**binding, **evidence}, graph_to_nmr=order, weight=weight, processing_id=row["processing_id"],
            source_sha256=row["sha256"], segment_index=row["segment"], thermal_sha256=conf["sha256"],
            thermal_segment_index=conf["segment_index"], thermal_path=conf["path"],
            thermal_candidate_id=conf.get("candidate_id"), source_candidate_id=row.get("nmr_followup", {}).get("candidate_id"),
            degeneracy=conf["degeneracy"], g_hartree=conf["g_hartree"], stationary_identity=conf["stationary_identity"],
        ))
        for i in atom_ids:
            line = printed[order[i]]
            sites.setdefault(i, []).append(dict(
                case=row["case"], conformer=conf["index"], weight=weight, nmr_atom_index=order[i],
                optimization_atom_index=line.get("optimization_atom_index"),
                shielding_ppm=line["shielding_ppm"], chemical_shift_ppm=line["x"],
            ))
    reference = first["sticks"][0]["reference_ppm"]
    lines = []
    for i, values in sites.items():
        sigma = math.fsum(v["weight"] * v["shielding_ppm"] for v in values)
        lines.append(dict(atom_index=i, element=element, isotope=isotope, shielding_ppm=sigma,
                          reference_ppm=reference, reference_name=spec["reference_name"],
                          x=reference-sigma, chemical_shift_ppm=reference-sigma, contributions=values))
    if "experimental" in request:
        compare_magnetic(lines, {**spec, "experimental": request["experimental"]})
    doc = result_document({"magnetic_lines": lines}, engine=report["engine"],
                          source={"reaction_sha256": digest, "members": members})
    curve = spectrum(doc, kind="nmr", fwhm=spec["fwhm"], **spec.get("options", {}))
    return dict(
        request=request, status="available", species=name, reaction_sha256=digest,
        ensemble_analysis_id=report["analysis_id"], spectral_ensemble_analysis_id=report["analysis_id"],
        temperature_k=report["conditions"]["temperature_k"], kind="nmr", nmr_exchange="fast",
        calibration=calibration, site_index_basis="thermal_graph_zero_based", members=members,
        **{k: curve[k] for k in ("points", "sticks", "x_unit", "y_unit", "parameters")},
    )


def _spectral_alignment(
    thermal: list[dict[str, Any]], donor: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Index donor records by the target's own index; labels and row order are not identities."""
    stations = {row.get("stationary_identity"): row for row in donor}
    indices = {row["index"] for row in thermal}
    if (not all(stations) or len(stations) != len(donor) or len(thermal) != len(donor)
            or len(indices) != len(thermal) or indices != {row["index"] for row in donor}
            or {row.get("stationary_identity") for row in thermal} != stations.keys()):
        raise ValueError("spectral_temperature_conformer_inventory_mismatch")
    return {row["index"]: stations[row["stationary_identity"]] for row in thermal}


def weighted_spectrum(request, rows, read, *, readers=None):
    result = {"request": request, "status": "blocked"}
    try:
        raw, digest = read(request["reaction_path"])
        if digest != request["reaction_sha256"]:
            raise ValueError("spectral_ensemble_revision_mismatch")
        report = json.loads(raw)
        if "nmr_exchange" in request:
            return _fast_nmr(request, rows, read, readers, report, digest)
        anchor = report
        if report.get("schema_version") == "molecular.cycles.v1":
            cases = {case["id"]: case for case in report["runs"]}
            report = cases[request["case_id"]]
            anchor = cases[request["spectral_case_id"]]
        elif "case_id" in request or "spectral_case_id" in request:
            raise ValueError("spectral_temperature_cases_require_cycle_report")
        name = request["species"]
        ensemble = report["ensembles"][name]
        if report["schema_version"] != "molecular.reaction.v1" or ensemble["status"] != "complete":
            raise ValueError("complete_thermochemical_ensemble_required")
        thermal = [row for row in report["conformers"] if row["species"] == name]
        conformers = {row["index"]: row for row in thermal}
        anchor_rows = conformers
        if anchor is not report:
            anchor_rows = _spectral_alignment(
                thermal, [row for row in anchor["conformers"] if row["species"] == name],
            )
            model_fields = ("method", "basis", "environment", "solvation_model", "energy_scope", "layer_model")
            if (
                anchor["engine"] != report["engine"]
                or anchor["ensembles"][name]["status"] != "complete"
                or any(anchor["conditions"].get(k) != report["conditions"].get(k) for k in model_fields)
                or any(conf["degeneracy"] != anchor_rows[i]["degeneracy"] for i, conf in conformers.items())
            ):
                raise ValueError("spectral_temperature_conformer_inventory_mismatch")
            # Identical harmonic modes do not identify the solvent or dispersion
            # treatment. Compare the frequency routes, not optional SP corrections.
            for i, conf in conformers.items():
                thermal_route = conf.get("route_corrections")
                donor_route = anchor_rows[i].get("route_corrections")
                if thermal_route is not None and donor_route is not None and thermal_route != donor_route:
                    result["route_conflict"] = dict(
                        conformer=i, source_conformer=anchor_rows[i]["index"],
                        thermal=thermal_route, spectral=donor_route,
                    )
                    raise ValueError("spectral_temperature_route_corrections_mismatch")
        t = report["conditions"].get("temperature_k")
        if not finite(t) or t <= 0 or not conformers or len(conformers) != ensemble["requested"]:
            raise ValueError("complete_temperature_population_required")
        minimum = min(conf["g_hartree"] for conf in conformers.values())
        beta = physical_constants["Hartree energy"][0] / (Boltzmann * t)
        exponents = [math.log(conf["degeneracy"]) - beta * (conf["g_hartree"] - minimum)
                     for conf in conformers.values()]
        partition = logsumexp(exponents)
        if any(not math.isclose(conf["weight"], math.exp(log_weight - partition), rel_tol=0, abs_tol=1e-10)
               for conf, log_weight in zip(conformers.values(), exponents, strict=True)):
            raise ValueError("spectral_temperature_population_mismatch")
        bindings = request["members"]
        if (
            not bindings
            or any(
                type(member["case"]) is not int
                or not 0 <= member["case"] < len(rows)
                or type(member["conformer"]) is not int
                for member in bindings
            )
            or len({m["case"] for m in bindings}) != len(bindings)
            or sorted(m["conformer"] for m in bindings) != sorted(conformers)
        ):
            raise ValueError("each_conformer_requires_one_distinct_spectral_case")
        first = rows[bindings[0]["case"]]
        if first["status"] != "available" or first["parameters"]["normalize"]:
            raise ValueError("available_unnormalized_spectrum_required")
        if first["kind"] == "raman" and first["parameters"]["temperature_k"] != t:
            raise ValueError("raman_intensity_requires_target_population_temperature")
        contributions = []
        for member in bindings:
            row, conf = rows[member["case"]], conformers[member["conformer"]]
            donor = anchor_rows[member["conformer"]]
            if (
                row["status"] != "available"
                or conf["status"] != "used"
                or (row["engine"], row["sha256"], row["segment"]) != (
                    report["engine"], donor["sha256"], donor["segment_index"]
                )
            ):
                raise ValueError("spectral_case_does_not_match_conformer_output")
            if any(item["reason"] == "unreported_raman_activity" for item in row.get("omitted", [])):
                result["incomplete_member"] = {"case": member["case"], "conformer": member["conformer"]}
                raise ValueError("complete_raman_mode_activities_required_for_weighting")
            if any(row[k] != first[k] for k in ("parameters", "kind", "x_unit", "y_unit")):
                raise ValueError("common_spectral_grid_units_and_settings_required")
            if row["kind"] in ("epr", "nmr") and any(
                row["request"].get(key) != first["request"].get(key)
                for key in ("microwave_ghz", "directions", "element", "reference_name", "reference_ppm")
            ):
                raise ValueError("incompatible_magnetic_spectrum_settings")
            if row["kind"] == "nmr" and (row.get("nmr_reference") != first.get("nmr_reference")
                    or row["request"].get("isotope") != first["request"].get("isotope")):
                raise ValueError("incompatible_magnetic_spectrum_settings")
            weight = conf["weight"]
            if not finite(weight) or not 0 <= weight <= 1:
                raise ValueError("invalid_conformer_population")
            contributions.append(dict(
                case=member["case"], conformer=member["conformer"], weight=weight,
                processing_id=row["processing_id"], source_sha256=row["sha256"],
                segment_index=row["segment"], thermal_sha256=conf["sha256"],
                thermal_segment_index=conf["segment_index"], thermal_path=conf.get("path"),
                thermal_candidate_id=conf.get("candidate_id"), source_candidate_id=donor.get("candidate_id"),
                **({"source_conformer": donor["index"], "stationary_identity": conf["stationary_identity"]}
                   if anchor is not report else {}),
                degeneracy=conf["degeneracy"], g_hartree=conf["g_hartree"],
            ))
        if not math.isclose(math.fsum(m["weight"] for m in contributions), 1, abs_tol=1e-9):
            raise ValueError("conformer_populations_must_sum_to_one")
        points = [
            {"x": point["x"], "y": math.fsum(
                m["weight"] * rows[m["case"]]["points"][i]["y"] for m in contributions
            )}
            for i, point in enumerate(first["points"])
        ]
        if anchor is not report:
            result["spectral_case_temperature_k"] = anchor["conditions"]["temperature_k"]
        result.update(status="available", species=name, reaction_sha256=digest,
                      ensemble_analysis_id=report["analysis_id"], kind=first["kind"],
                      spectral_ensemble_analysis_id=anchor["analysis_id"],
                      temperature_k=report.get("conditions", {}).get("temperature_k"),
                      x_unit=first["x_unit"], y_unit=first["y_unit"],
                      members=contributions, points=points)
    except (ValueError, TypeError, KeyError, IndexError, OSError, OverflowError) as exc:
        result["reason"] = str(exc)
    return result


def _thermal_sources(
    spec: dict[str, Any], read: Callable[[str], tuple[bytes, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand only selected, complete vibrational ensembles to normal manual bindings."""
    allowed = {"reaction_path", "reaction_sha256", "species", "case_ids", "spectral_case_id",
               "kind", "fwhm", "options"}
    if not isinstance(spec, dict) or set(spec) - allowed or spec.get("kind") not in ("ir", "raman"):
        raise ValueError("vibrational_ensemble_spec_required")
    if (not {"reaction_path", "reaction_sha256", "species", "kind", "fwhm"} <= spec.keys()
            or not isinstance(spec.get("options", {}), dict)):
        raise ValueError("ensemble_requires_pinned_reaction_species_kind_and_fwhm")
    raw, digest = read(spec["reaction_path"])
    if digest != spec["reaction_sha256"]:
        raise ValueError("spectral_ensemble_revision_mismatch")
    table = json.loads(raw)
    name = spec["species"]
    if table["schema_version"] == "molecular.cycles.v1":
        cases = {row["id"]: row for row in table["runs"]}
        targets = spec.get("case_ids")
        if (len(cases) != len(table["runs"]) or not isinstance(targets, list) or not targets
                or len(set(targets)) != len(targets) or any(key not in cases for key in targets)
                or "spectral_case_id" not in spec or spec["spectral_case_id"] not in cases):
            raise ValueError("explicit_unique_temperature_and_spectral_cases_required")
        donor = cases[spec["spectral_case_id"]]
    elif table["schema_version"] == "molecular.reaction.v1" and not {"case_ids", "spectral_case_id"} & spec.keys():
        donor, cases, targets = table, {None: table}, [None]
    else:
        raise ValueError("spectral_temperature_cases_require_cycle_report")

    def complete(case: dict[str, Any]) -> list[dict[str, Any]]:
        ensemble = case["ensembles"].get(name, {})
        selected = [row for row in case.get("conformers", []) if row["species"] == name]
        if (ensemble.get("status") != "complete" or not selected
                or not len(selected) == ensemble["requested"] == ensemble["used"]
                or any(row["status"] != "used" or type(row["index"]) is not int for row in selected)
                or {row["index"] for row in selected} != set(range(len(selected)))):
            raise ValueError("complete_thermochemical_ensemble_required")
        return sorted(selected, key=lambda row: row["index"])

    inventory = complete(donor)
    conditions = donor["conditions"]
    settings = dict(spec.get("options", {}))
    if settings.get("bounds") is None and len(inventory) > 1:
        # Project once on the union of all donor modes, rather than interpolating
        # independent grids or using the first conformer's window.
        width, scale = spec["fwhm"], settings.get("scale_factor", 1)
        if not finite(width) or width <= 0 or not finite(scale) or scale <= 0:
            raise ValueError("positive_spectrum_width_and_scale_required")
        laser = settings.get("laser_wavelength_nm")
        limit = 1e7 / laser if spec["kind"] == "raman" and laser is not None and finite(laser) and laser > 0 else math.inf
        centers = [v * scale for row in inventory for v in row["frequencies_cm1"] if finite(v) and 0 < v < limit]
        if centers:
            settings["bounds"] = list(default_spectrum_bounds(centers, width))
    sources: list[dict[str, Any]] = []
    weighted: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, int]]] = {}
    for key in targets:
        target = cases[key]
        thermal = complete(target)
        options = dict(settings)
        if spec["kind"] == "raman":
            temperature = target["conditions"]["temperature_k"]
            if options.setdefault("temperature_k", temperature) != temperature:
                raise ValueError("raman_intensity_requires_target_population_temperature")
        # Reuse IR sticks and projections at every temperature. Raman Stokes
        # factors instead require one projection per population temperature.
        projection = identity(options)
        if projection not in groups:
            members = []
            for conf in inventory:
                members.append({"case": len(sources), "conformer": conf["index"]})
                sources.append(dict(
                    engine=donor["engine"], method=conditions["method"], basis=conditions["basis"],
                    path=conf["path"], expected_sha256=conf["sha256"], segment_index=conf["segment_index"],
                    kind=spec["kind"], fwhm=spec["fwhm"], options=options,
                ))
            groups[projection] = members
        # Shared projections retain donor order. Rebind each population separately;
        # never mutate another temperature's bindings or repair a manual selection.
        selected = groups[projection]
        if donor is not target:
            aligned = _spectral_alignment(thermal, inventory)
            indices = {row["index"]: index for index, row in aligned.items()}
            selected = [dict(item, conformer=indices[item["conformer"]]) for item in selected]
        request = dict(species=name, reaction_path=spec["reaction_path"], reaction_sha256=digest,
                       members=selected)
        if "spectral_case_id" in spec:
            request.update(case_id=key, spectral_case_id=spec["spectral_case_id"])
        weighted.append(request)
    return sources, weighted


def _reference_route(
    text: str, engine: str, model: dict[str, Any], *, manual: bool = False,
) -> str:
    """Compare one echoed NMR route, not e.g. the method from an earlier optimization."""
    from .molecular_irc import check_model

    if engine == "gaussian":
        routes = [
            re.split(r"\n[ \t]*(?:-{3,}|\r?\n)", text[start.start():], maxsplit=1)[0]
            for start in re.finditer(r"(?m)^[ \t]*#", text)
        ]
    else:
        if re.search(r"(?im)^[ \t]*(?:\|\s*\d+>\s*)?%(?:cpcm|basis|method)\b", text):
            raise ValueError("unsupported_nmr_reference_model_block")
        routes = re.findall(r"(?m)^[ \t]*(?:\|\s*\d+>\s*)?(!.*)$", text)
    if len(routes) != 1 or (not manual and not re.search(r"\bnmr\b", routes[0], re.I)):
        raise ValueError("one_printed_nmr_route_required")
    route = " ".join(routes[0].split())
    check_model(route, model)
    if model["environment"] != "gas" and ((not manual and not model.get("solvation_model")) or not re.search(
            r"""(?i)\b(?:Solvent\s*=\s*|(?:SMD|CPCM|COSMO)\s*\(\s*)["']?"""
            + re.escape(model["environment"]) + r"""["']?\s*(?:,|\)|$)""", route,
    )):
        raise ValueError("explicit_nmr_solvent_and_model_required")
    return route


def _nmr_standard(
    spec: dict[str, Any], row: dict[str, Any], text: str, sample: str,
    load: Callable[..., tuple[dict[str, Any], str, str, dict[str, Any]]],
) -> dict[str, Any]:
    """Use exactly one declared nucleus. Isotopes are user declarations, not inferred from symbols."""
    if spec["kind"] != "nmr" or any(k in spec for k in ("reference_ppm", "reference_method", "reference_basis")):
        raise ValueError("choose_manual_or_calculated_nmr_reference")
    gaussian = spec["engine"] == "gaussian"
    row["sample_shieldings"] = _shieldings(sample, spec["element"], gaussian)
    ref = spec["reference_source"]
    fields = {"task_id", "task_analysis_id", "analysis_id", "calculation_id", "path", "expected_sha256",
              "engine", "segment_index", "sample_index", "atom_index", "isotope"}
    if (not isinstance(ref, dict) or ref.keys() - fields
            or not ("task_id" in ref or ("path" in ref and "expected_sha256" in ref))
            or ("task_id" not in ref and {"analysis_id", "task_analysis_id", "calculation_id"} & ref.keys())
            or type(ref.get("atom_index")) is not int or ref["atom_index"] < 0):
        raise ValueError("pinned_nmr_reference_and_one_atom_index_required")
    isotope = spec.get("isotope")
    if (not isinstance(isotope, str) or not re.fullmatch(r"[1-9]\d{0,2}" + re.escape(spec["element"]), isotope)
            or ref.get("isotope") != isotope):
        raise ValueError("matching_declared_nmr_isotope_required")
    if ref.get("engine", spec["engine"]) != spec["engine"]:
        raise ValueError("nmr_reference_engine_mismatch")
    if not isinstance(spec.get("environment"), str) or not spec["environment"].strip():
        raise ValueError("explicit_nmr_reference_environment_required")
    model = {k: spec[k] for k in ("method", "basis", "environment", "solvation_model") if k in spec}
    route = _reference_route(text, spec["engine"], model)
    reference: dict[str, Any] = {"name": spec["reference_name"], "declared_isotope": isotope, **model}
    row["nmr_reference"] = reference
    other = {**ref, "engine": spec["engine"], "method": spec["method"], "basis": spec["basis"], "kind": "nmr"}
    _, full, selected, _ = load(other, reference)
    if any(info["sample_count"] != 1 and "sample_index" not in request
           for info, request in ((row, spec), (reference, ref))):
        raise ValueError("explicit_nmr_sample_index_required")
    reference["route"] = _reference_route(full, spec["engine"], model)
    row["route"] = route
    if reference["route"].casefold() != route.casefold():
        raise ValueError("nmr_reference_route_mismatch")
    records = _shieldings(selected, spec["element"], gaussian)
    site = next((item for item in records if item["atom_index"] == ref["atom_index"]), None)
    if not site:
        raise ValueError("declared_nmr_reference_site_missing")
    reference.update(site, unit="ppm")
    return {**spec, "reference_ppm": site["shielding_ppm"],
            "reference_method": spec["method"], "reference_basis": spec["basis"]}


def _batch_identity(rows: list[Any], compared: list[Any], weighted: list[Any]) -> str:
    if weighted:
        return identity([rows, compared, weighted])
    return identity([rows, compared] if compared else rows)


def vibrational_archive(document: dict[str, Any]) -> bool:
    rows = document.get("rows")
    return (document.get("schema_version") == "molecular.spectra.v1"
            and isinstance(rows, list) and bool(rows)
            and all(isinstance(r, dict) and r.get("status") == "available"
                    and r.get("kind") in ("ir", "raman") and r["kind"] == rows[0]["kind"] for r in rows))


def archived_vibrations(document: dict[str, Any]) -> dict[str, Any]:
    """Use saved curves, rebuilding only the samples omitted in compact rows."""
    if not vibrational_archive(document):
        raise ValueError("available_ir_or_raman_batch_required")
    rows = document["rows"]
    if document.get("detail") == "compact":
        rows = [dict(row) for row in rows]
        for row in rows:
            spec, lines = row["request"], row["sticks"]
            data = {"vibfreqs": [line["frequency_cm1"] for line in lines]}
            if row["kind"] == "ir":
                data["vibirs"] = [line["weight"] for line in lines]
            else:
                data["vibramans"] = [line["activity_angstrom4_dalton"] for line in lines]
            doc = result_document(data, engine=row["engine"], source=row["source"])
            curve = spectrum(doc, kind=row["kind"], fwhm=spec["fwhm"], **spec.get("options", {}))
            row["points"] = curve["points"]
    analysis = _batch_identity(rows, document["comparisons"], document["weighted"])
    if "experimental_trace" in document:
        analysis = identity([analysis, document["experimental_trace"]])
    if analysis != document.get("analysis_id"):
        raise ValueError("archived_vibration_analysis_identity_mismatch")
    return {**document, "rows": rows}


def archived_nmr(document: dict[str, Any]) -> dict[str, Any]:
    """Restore omitted samples for compact reports, not weights or assignments."""
    rows = document.get("rows")
    if (document.get("schema_version") != "molecular.spectra.v1" or not isinstance(rows, list)
            or not rows or any(not isinstance(row, dict) or row.get("kind") != "nmr"
                               or row.get("status") != "available" for row in rows)):
        raise ValueError("available_nmr_batch_required")
    if document.get("detail") == "compact":
        rows = [dict(row) for row in rows]
        for row in rows:
            spec = row["request"]
            doc = result_document({"magnetic_lines": row["sticks"]}, engine=row["engine"], source=row["source"])
            curve = spectrum(doc, kind="nmr", fwhm=spec["fwhm"], **spec.get("options", {}))
            row["points"] = curve["points"]
    # The full analysis ID includes the original samples (even on compact
    # reports), site mappings, reference, comparisons and population evidence.
    if _batch_identity(rows, document["comparisons"], document["weighted"]) != document.get("analysis_id"):
        raise ValueError("archived_nmr_analysis_identity_mismatch")
    return {**document, "rows": rows}


def batch(p, source, readers, *, cached_projection=None, resolve_task=None):
    cache: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    snapshots: dict[str, tuple[bytes, str]] = {}
    samples: dict[tuple[Any, ...], tuple[str, dict[str, Any]]] = {}
    projections = {}
    native_reports = {}
    rows = []
    tracks = {}
    reused = 0
    detail = p.get("detail", "full")
    if detail not in ("full", "compact"):
        raise ValueError("spectral_detail_must_be_full_or_compact")

    def read_weight_source(path):
        if path not in snapshots:
            snapshots[path] = source(path)
        return snapshots[path]

    if "ensemble" in p:
        if "sources" in p or "weighted" in p:
            raise ValueError("choose_ensemble_or_manual_spectrum_sources")
        try:
            sources, bindings = _thermal_sources(p["ensemble"], read_weight_source)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid_thermal_spectrum_binding") from exc
    else:
        sources, bindings = p["sources"], p.get("weighted", [])

    def load(
        s: dict[str, Any], row: dict[str, Any],
    ) -> tuple[dict[str, Any], str, str, dict[str, Any]]:
        # A supplied task is a binding, not a label for an arbitrary path.
        # Resolve before consulting caches shared with manual source rows.
        if "task_id" in s:
            if resolve_task is None:
                raise ValueError("analyzed_project_task_required")
            s = resolve_task(s)
            for field in ("task_id", "task_analysis_id", "calculation_id"):
                if s.get(field):
                    row[field] = s[field]
        engine, path, kind = s["engine"], s["path"], s["kind"]
        key = engine, path, s.get("segment_index")
        if path not in snapshots:
            snapshots[path] = source(path)
        raw, digest = snapshots[path]
        row.update(path=path, sha256=digest, engine=engine, kind=kind)
        if s.get("expected_sha256", digest) != digest:
            raise ValueError("spectral_source_revision_mismatch")
        if key not in cache:
            version, reader = readers[engine]
            cache[key] = (
                *reader(path, raw, segment_index=key[2], spectral=True),
                version,
            )
        text, segment, printed, version = cache[key]
        gaussian = engine == "gaussian"
        route = " ".join(
            re.findall(
                r"(?m)^[ \t]*#.*$" if gaussian else r"(?m)^[ \t]*(?:\|\s*\d+>\s*)?!.*$", text
            )
        )
        row.update(
            reader=version,
            segment=segment["segment_index"],
            route=route,
        )
        for field in ("method", "basis"):
            if not s[field].strip() or not re.search(
                r"(?<![\w+-])" + re.escape(s[field]) + r"(?![\w+-])", route, re.I
            ):
                raise ValueError("method_or_basis_not_confirmed")
        sample_key = (*key, kind, identity(s.get("sample_index")))
        if sample_key not in samples:
            samples[sample_key] = select_sample(text, segment, s, kind)
        sampled, scope = samples[sample_key]
        row.update(scope)
        if not gaussian and kind in ("ir", "raman") and scope["sample_count"] != 1:
            raise ValueError("ambiguous_orca_vibration_blocks")
        return s, text, sampled, printed

    for i, s in enumerate(sources):
        row: dict[str, Any] = dict(case=i, status="blocked", request=s)
        rows.append(row)
        try:
            s, full, text, printed = load(s, row)
            engine, kind, route = s["engine"], s["kind"], row["route"]
            gaussian = engine == "gaussian"
            if "nmr_followup" in s:
                from .molecular_followup import verify_nmr_followup

                model = {k: s[k] for k in ("method", "basis", "environment", "solvation_model") if k in s}
                row["nmr_followup"] = verify_nmr_followup(
                    s, row, _reference_route(full, engine, model), read_weight_source, readers[engine][1],
                )
            if "reference_source" in s:
                s = _nmr_standard(s, row, full, text, load)
                row["sample_environment_checked"] = True
            elif kind == "nmr" and "environment" in s:
                # An external shielding calibrates the shift, not the sample's solvent.
                # Preserve the raw nuclei even if the declared sample model conflicts.
                row["sample_shieldings"] = _shieldings(text, s["element"], gaussian)
                model = {k: s[k] for k in ("method", "basis", "environment", "solvation_model") if k in s}
                row["route"] = _reference_route(full, engine, model, manual=True)
                row["sample_environment_checked"] = True
            if kind == "nmr" and "reference_environment" in s:
                if not isinstance(s["reference_environment"], str) or not s["reference_environment"].strip():
                    raise ValueError("manual_reference_environment_required")
                if "reference_source" in s:
                    raise ValueError("manual_reference_environment_not_calculated_reference")
                row["manual_reference_environment"] = s["reference_environment"]
            if kind in ("epr", "nmr"):
                data = dict(magnetic_lines=magnetic(text, s, gaussian, sites=row.get("sample_shieldings")))
                if "nmr_followup" in row:
                    from ase.data import chemical_symbols

                    matched = row["nmr_followup"]
                    for line in data["magnetic_lines"]:
                        site = line["atom_index"]
                        if (not 0 <= site < len(matched["atomnos"])
                                or chemical_symbols[matched["atomnos"][site]] != line["element"]):
                            raise ValueError("nmr_followup_shielding_atom_mismatch")
                        line["optimization_atom_index"] = matched["atom_map"][site]
                if "experimental" in s:
                    compare_magnetic(data["magnetic_lines"], s)
            elif kind == "uv_vis":
                check_uv_scale(s.get("options", {}).get("scale_factor", 1))
                roots = transitions(text, gaussian)
                if "expected_roots" in s:
                    expected = s["expected_roots"]
                    if (
                        not isinstance(expected, list)
                        or not expected
                        or any(type(root) is not int or root < 1 for root in expected)
                        or len(set(expected)) != len(expected)
                    ):
                        raise ValueError("distinct_positive_expected_roots_required")
                    observed = {root["root"] for root in roots}
                    row.update(missing_roots=sorted(set(expected) - observed), unexpected_roots=sorted(observed - set(expected)))
                    if row["missing_roots"] or row["unexpected_roots"]:
                        raise ValueError("printed_excited_roots_mismatch")
                data = dict(
                    etenergies=[r["energy_ev"] / WAVENUMBER_EV for r in roots],
                    etoscs=[r["f"] for r in roots],
                    roots=roots,
                )
            elif kind in ("ir", "raman"):
                data = vibrational(text, printed, kind, gaussian)
            else:
                raise ValueError("unsupported_spectrum")
            doc = result_document(
                data,
                engine=engine,
                source={
                    k: row[k]
                    for k in ("path", "sha256", "reader", "segment", "route", "sample_index", "nmr_reference", "nmr_followup")
                    if k in row
                },
            )
            processing = identity([VERSION, doc["analysis_id"], kind, s["fwhm"], s.get("options", {})])
            if processing not in projections:
                project = partial(spectrum, doc, kind=kind, fwhm=s["fwhm"], **s.get("options", {}))

                if cached_projection is None:
                    projections[processing] = project()
                else:
                    projections[processing], hit = cached_projection(processing, project)
                    reused += int(hit)
            result = dict(projections[processing])
            if result["status"] != "available":
                raise ValueError(result["reason"])
            result["sticks"] = [dict(v) for v in result["sticks"]]
            if kind == "raman" and not gaussian:
                # A missing printed row is not evidence of zero activity. Keep
                # partial line lists inspectable without certifying a mixture.
                reported = set(data["mode_indices"])
                laser = 1e7 / result["parameters"]["laser_wavelength_nm"]
                missing = [
                    dict(mode_index=m["mode_index"], frequency_cm1=m["frequency_cm1"],
                         reason="unreported_raman_activity")
                    for m in printed["modes"]
                    if 0 < m["frequency_cm1"] < laser and m["mode_index"] not in reported
                ]
                result["omitted"] = [*result["omitted"], *missing]
            if "expected_stick_count" in s:
                count = s["expected_stick_count"]
                if type(count) is not int or count < 1:
                    raise ValueError("positive_expected_stick_count_required")
                row["observed_stick_count"] = len(result["sticks"])
                if count != row["observed_stick_count"]:
                    raise ValueError("spectral_stick_count_mismatch")
            if "native_assignments" in s:
                assignments = s["native_assignments"]
                if not assignments or not s["assignment_evidence"].strip():
                    raise ValueError("assignment_evidence_required")
                wave_path = s["wavefunction_path"]
                if wave_path not in snapshots:
                    snapshots[wave_path] = source(wave_path)
                digest_wave = snapshots[wave_path][1]
                if s.get("wavefunction_sha256", digest_wave) != digest_wave:
                    raise ValueError("native_assignment_wavefunction_revision_mismatch")
                for assignment in assignments:
                    native_path = assignment["result_path"]
                    if native_path not in snapshots:
                        snapshots[native_path] = source(native_path)
                    raw_native, native_hash = snapshots[native_path]
                    if assignment.get("result_sha256", native_hash) != native_hash:
                        raise ValueError("native_assignment_result_revision_mismatch")
                    if native_hash not in native_reports:
                        native_reports[native_hash] = json.loads(raw_native)
                    native = native_reports[native_hash]
                    if (
                        native["schema_version"] != "molecular.native.v1"
                        or native["source_sha256"] != digest_wave
                        or native["status"] != "analyzed"
                    ):
                        raise ValueError("native_assignment_source_mismatch")
                    lines = [r for r in result["sticks"] if r["index"] == assignment["index"]]
                    if len(lines) != 1:
                        raise ValueError("unknown_spectral_index")
                    line = lines[0]
                    link = dict(
                        native_sha256=native_hash,
                        wavefunction_sha256=digest_wave,
                        analysis_id=native["analysis_id"],
                        family=native["family"],
                        basis="user_assignment",
                    )
                    if native["family"] == "reactivity":
                        site = assignment["source_index"]
                        atoms = [a for a in native["result"]["atoms"] if a["sourceIndex"] == site]
                        if len(atoms) != 1 or (
                            kind == "nmr"
                            and (
                                line["atom_index"] + 1 != site
                                or atoms[0]["element"] != line["element"]
                            )
                        ):
                            raise ValueError("native_assignment_atom_mismatch")
                        link.update({k: v for k, v in atoms[0].items() if k not in link})
                    elif native["family"] == "wavefunction":
                        quantities = native["result"]
                        if kind != "nmr" or quantities.get("kind") != "charges" or quantities.get("unit") != "e":
                            raise ValueError("native_charge_assignment_requires_nmr_site")
                        site = assignment["source_index"]
                        atoms = [atom for atom in quantities["atoms"] if atom["sourceIndex"] == site]
                        if (
                            len(atoms) != 1 or line["atom_index"] + 1 != site
                            or atoms[0]["element"] != line["element"] or not finite(atoms[0]["value"])
                        ):
                            raise ValueError("native_assignment_atom_mismatch")
                        link.update(source_index=site, element=atoms[0]["element"],
                                    charge_e=atoms[0]["value"], method=quantities["method"])
                    elif native["family"] == "surface":
                        link["extremum"] = next(
                            (
                                e
                                for e in native["result"]["extrema"]
                                if e["id"] == assignment["extremum"]
                            ),
                            None,
                        )
                        if link["extremum"] is None:
                            raise ValueError("unknown_surface_extremum")
                    elif native["family"] == "interaction":
                        link["field"] = native["result"]["fields"][assignment["field"]]["id"]
                    else:
                        raise ValueError("unsupported_assignment_family")
                    line.setdefault("native_links", []).append(link)
            for stick in result["sticks"]:
                j = stick["index"]
                if "mode_indices" in data:
                    stick["mode_index"] = data["mode_indices"][j]
                if kind == "raman":
                    stick["activity_angstrom4_dalton"] = data["vibramans"][j]
                    if "raman_depolarizations" in data:
                        stick["depolarization_ratio"] = data["raman_depolarizations"][j]
                if kind == "uv_vis":
                    stick.update(roots[j])
                    # Only native absorption tables can supply a printed wavenumber.
                    stick["energy_cm1"] = roots[j].get("printed_wavenumber_cm1", data["etenergies"][j])
                    config = stick.get("configuration")
                    if config and s.get("series"):
                        k = (
                            engine,
                            " ".join(route.casefold().split()),
                            s["series"],
                            stick["symmetry"],
                            config,
                        )
                        if (
                            sum(
                                r.get("configuration") == config
                                and r.get("symmetry") == stick["symmetry"]
                                for r in roots
                            )
                            == 1
                        ):
                            previous = tracks.get(k)
                            if previous and previous[0] != doc["analysis_id"]:
                                stick["previous_candidate_root"] = previous[1]
                                stick["previous_case"] = previous[2]
                            tracks[k] = doc["analysis_id"], stick["root"], i
            row.update(result)
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OSError,
            OverflowError,
            AttributeError,
        ) as exc:
            row["reason"] = str(exc)
    compared = [compare_sticks(spec, rows) for spec in p.get("comparisons", [])]

    weighted = [weighted_spectrum(spec, rows, read_weight_source, readers=readers) for spec in bindings]
    analysis_id = _batch_identity(rows, compared, weighted)
    if detail == "compact":
        rows = [{key: val for key, val in row.items() if key != "points"} for row in rows]
    return dict(
        schema_version="molecular.spectra.v1",
        parsed_segments=len(cache),
        processed_spectra=len(projections),
        reused_spectra=reused,
        detail=detail,
        rows=rows,
        comparisons=compared,
        weighted=weighted,
        scientifically_qualified=False,
        analysis_id=analysis_id,
    )
