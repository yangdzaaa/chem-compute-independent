"""Portable molecular analyses over cclib quantities, independent of engines/UI.

Spectral projections and Cartesian mode normalization adapt Ester Studio 2.2.3
spectroscopy.ts and scientific-analysis.ts (Zixuan Zhang, unofficial adaptation;
see ester_studio_LICENSE.txt). Raw quantities always retain cclib's units.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from scipy.constants import Boltzmann, Planck, c, electron_volt, physical_constants

VERSION = "chem.compute.molecular-analysis.v1"
EV_NM = Planck * c / electron_volt * 1e9
HARTREE_EV = physical_constants["Hartree energy in eV"][0]
WAVENUMBER_EV = Planck * c * 100 / electron_volt
UNITS = {"atomcoords": "angstrom", "atommasses": "dalton", "scfenergies": "eV",
    "moenergies": "eV", "etenergies": "cm^-1", "vibfreqs": "cm^-1",
    "ccenergies": "eV", "mpenergies": "eV", "scanenergies": "eV",
    "vibirs": "km/mol", "vibramans": "angstrom^4/dalton", "enthalpy": "hartree",
    "freeenergy": "hartree", "zpve": "hartree", "entropy": "hartree/K",
    "temperature": "K", "pressure": "atm", "moments": {"origin": "angstrom", "dipole": "debye", "higher_multipoles": "cclib documented order-dependent units"},
    "nmrtensors": "ppm", "nmrcouplingtensors": "Hz"}


def identity(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
        separators=(",", ":")).encode()).hexdigest()


def finite(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def scientific_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): scientific_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scientific_json(item) for item in value]
    if hasattr(value, "tolist"):
        return scientific_json(value.tolist())
    if hasattr(value, "total_seconds"):
        return {"seconds": value.total_seconds()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def result_document(data: dict[str, Any], *, engine: str, source: dict[str, Any]) -> dict[str, Any]:
    # A lossless data object is saved once; views refer to its content identity.
    document = {"schema_version": VERSION, "engine": engine, "source": source,
        "units": UNITS, "data": scientific_json(data),
        "numerical_conventions": {"reader_values": "cclib native units and its own versioned conversion constants",
            "spectral_cm1_to_ev": WAVENUMBER_EV, "spectral_ev_nm": EV_NM,
            "spectral_constants": "exact SI h,c,e; converted values do not overwrite source quantities"},
        "scientific_qualification_passed": False}
    document["analysis_id"] = "analysis." + identity(document)
    return document


def frontier_orbitals(document: dict[str, Any]) -> dict[str, Any]:
    data = document["data"]
    energies, homos = data.get("moenergies", []), data.get("homos", [])
    occupations = data.get("mooccs", [])
    channels = []
    if len(energies) > 2 or len(homos) > 2 or len(occupations) > len(energies):
        raise ValueError("orbital_spin_channel_count_mismatch")
    for spin, values in enumerate(energies):
        label = "restricted" if len(energies) == 1 else ("alpha" if spin == 0 else "beta")
        occupied = occupations[spin] if spin < len(occupations) else None
        # cclib uses two HOMO indices on one shared energy axis for ROHF.
        # On two separate axes a missing beta index cannot be inferred from alpha.
        indices = homos if len(energies) == 1 else homos[spin:spin + 1]
        if occupied is not None and len(occupied) != len(values):
            raise ValueError("orbital_occupation_energy_count_mismatch")
        if occupied is not None:
            valid = all(finite(v) and 0 <= v <= (2 if len(energies) == 1 else 1) for v in occupied)
        else:
            valid = bool(indices) and all(type(i) is int and -1 <= i < len(values) for i in indices)
        if not valid:
            channels.append({"spin": label, "status": "occupation_unavailable",
                             "homo": None, "lumo": None, "gap": None})
            continue
        rows = []
        missing = []
        for i, energy in enumerate(values):
            if occupied is not None:
                occupation = occupied[i]
                occupied_flag = occupation > 1e-8
            else:
                occupied_flag = i <= max(indices)
                if len(energies) > 1:
                    occupation = int(occupied_flag)
                elif len(homos) > 1:
                    occupation = int(i <= homos[0]) + int(i <= homos[1])
                elif data.get("mult", 1) == 1:
                    occupation = 2 * int(occupied_flag)
                else:
                    occupation = None
            if not finite(energy):
                energy = None
                missing.append(i)
            rows.append({"index": i, "energy": energy, "occupation": occupation, "occupied": occupied_flag})
        filled = [row for row in rows if row["occupied"]]
        empty = [row for row in rows if not row["occupied"]]
        h = (max(filled, key=lambda row: row["energy"], default=None)
             if all(row["energy"] is not None for row in filled) else None)
        lumo = (min(empty, key=lambda row: row["energy"], default=None)
                if all(row["energy"] is not None for row in empty) else None)
        channels.append({"spin": label,
            **({"status": "incomplete", "missing_energy_indices": missing} if missing else {}),
            "orbitals": rows, "homo": h, "lumo": lumo,
            "gap": lumo["energy"] - h["energy"] if h and lumo else None,
            "occupation_source": "printed" if occupied is not None else "cclib.homos"})
    return {"channels": channels, "unit": "eV", "index_base": 0,
        "definition": "occupied/unoccupied orbital gap per spin channel", "analysis_id": document["analysis_id"]}


def default_spectrum_bounds(centers: list[float], fwhm: float) -> tuple[float, float]:
    return min(centers) - 5 * fwhm, max(centers) + 5 * fwhm


def check_uv_scale(scale_factor: Any) -> None:
    if not finite(scale_factor) or scale_factor != 1:
        raise ValueError("uv_vis_vibrational_scale_unsupported")


def _state_annotations(data: dict[str, Any], index: int) -> dict[str, Any]:
    """Index native cclib arrays before filtering dark/invalid transitions."""
    result: dict[str, Any] = {}
    for key in ("etsyms", "etsecs"):
        if key not in data:
            continue
        values = data[key]
        if not isinstance(values, list) or len(values) != len(data["etenergies"]):
            result[key + "_status"] = "unmatched_state_count"
            continue
        result[key] = values[index]
    return result


def spectrum(document: dict[str, Any], *, kind: str, fwhm: float,
    axis: str = "eV", peak_shape: str = "gaussian", samples: int = 1001,
    bounds: list[float] | None = None, normalize: bool = False, scale_factor: float = 1,
    laser_wavelength_nm: float | None = None, temperature_k: float | None = None,
    activity_convention: str | None = None, activity_laser_wavelength_nm: float | None = None,
    wavelength_density: bool = False,
) -> dict[str, Any]:
    if kind not in {"uv_vis", "raman","ir","nmr","epr"} or peak_shape not in {"gaussian", "lorentzian"}:
        raise ValueError("unsupported_spectrum_kind_or_peak_shape")
    if not finite(fwhm) or fwhm <= 0 or not finite(scale_factor) or scale_factor <= 0:
        raise ValueError("positive_spectrum_width_and_scale_required")
    if type(samples) is not int or not 2 <= samples <= 100001:
        raise ValueError("spectrum_samples_out_of_range")
    if type(wavelength_density) is not bool or (
        wavelength_density and (kind != "uv_vis" or axis != "nm")
    ):
        raise ValueError("wavelength_density_requires_uv_vis_nm")
    data, sticks, omitted = document["data"], [], []
    if kind in {"nmr","epr"}:
        x_unit="ppm" if kind=="nmr" else "mT"
        unit="sites/"+x_unit
        if scale_factor!=1:
            raise ValueError("magnetic_scaling_unsupported")
        sticks=[dict(r,index=i,weight=1.0,center=r["x"]) for i,r in enumerate(data["magnetic_lines"])]
    elif kind=="ir":
        x_unit,unit="cm^-1","(km/mol)/(cm^-1)"
        intensities=data.get("vibirs",[])
        for i,v in enumerate(data.get("vibfreqs",[])):
            if not finite(v) or v<=0 or i>=len(intensities) or not finite(intensities[i]) or intensities[i]<0:
                omitted.append({"index":i,"reason":"nonpositive_frequency_or_missing_intensity"})
                continue
            sticks.append(dict(index=i,frequency_cm1=v,weight=intensities[i]))
    elif kind == "uv_vis":
        check_uv_scale(scale_factor)
        if axis not in {"eV", "nm"}:
            raise ValueError("absorption_axis_requires_eV_or_nm")
        strengths = data.get("etoscs", [])
        for index, energy in enumerate(data.get("etenergies", [])):
            strength = strengths[index] if index < len(strengths) else None
            if not finite(energy) or energy <= 0 or not finite(strength) or strength < 0:
                omitted.append({"index": index, "reason": "missing_or_invalid_energy_or_oscillator_strength"})
                continue
            sticks.append({"index": index, "energy_cm1": energy, "energy_ev": energy * WAVENUMBER_EV,
                           "weight": strength, **_state_annotations(data, index)})
        unit, x_unit = "f/eV", axis
    else:
        if not all(finite(v) and v > 0 for v in (laser_wavelength_nm, temperature_k)):
            raise ValueError("raman_requires_positive_laser_wavelength_nm_and_temperature_k")
        if activity_convention not in {"static", "dynamic"}:
            raise ValueError("raman_activity_convention_must_be_explicit_static_or_dynamic")
        if activity_convention == "dynamic" and (
            not finite(activity_laser_wavelength_nm)
            or not math.isclose(activity_laser_wavelength_nm, laser_wavelength_nm, abs_tol=1e-9)):
            raise ValueError("dynamic_raman_excitation_wavelength_mismatch")
        laser = 1e7 / laser_wavelength_nm
        activities = data.get("vibramans", [])
        for index, frequency in enumerate(data.get("vibfreqs", [])):
            activity = activities[index] if index < len(activities) else None
            if not finite(frequency) or not 0 < frequency < laser or not finite(activity) or activity < 0:
                omitted.append({"index": index, "reason": "missing_activity_or_non_stokes_mode"})
                continue
            # Raman population and laser factors use raw frequency; scaling is display only.
            thermal = -math.expm1(-Planck * c * 100 * frequency / (Boltzmann * temperature_k))
            weight = (laser - frequency) ** 4 * activity / (frequency * thermal)
            sticks.append({"index": index, "frequency_cm1": frequency, "weight": weight})
        unit, x_unit = "relative Stokes intensity/(cm^-1)", "cm^-1"
    if kind in {"ir", "raman"}:
        ids = data.get("mode_indices")
        if ids is not None:
            if (len(ids) != len(data["vibfreqs"]) or any(type(i) is not int or i < 0 for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("invalid_spectral_mode_indices")
            for line in [*sticks, *omitted]:
                line["mode_index"] = ids[line["index"]]
        for line in omitted:
            frequency = data["vibfreqs"][line["index"]]
            line["frequency_cm1"] = frequency
            if finite(frequency) and frequency > 0 and (kind == "ir" or frequency < laser):
                line["missing_positive_mode"] = True
        if kind == "raman":
            ratios = data.get("raman_depolarizations", data.get("raman_depolarization"))
            if ratios is not None and (len(ratios) != len(activities)
                    or any(not finite(r) or not 0 <= r <= .750001 for r in ratios)):
                raise ValueError("invalid_raman_depolarizations")
            for line in sticks:
                line["activity_angstrom4_dalton"] = activities[line["index"]]
                if ratios is not None:
                    line["depolarization_ratio"] = ratios[line["index"]]
    if not sticks:
        return {"status": "unavailable", "reason": "no_usable_spectral_data", "omitted": omitted}
    centers = [row["center"] if kind in {"nmr","epr"} else row["energy_ev"] if kind == "uv_vis" else row["frequency_cm1"] * scale_factor for row in sticks]
    low, high = default_spectrum_bounds(centers, fwhm)
    if kind == "uv_vis":
        low = max(min(centers) / 10, low)
        if axis == "nm":
            low, high = EV_NM / high, EV_NM / low
    low, high = bounds if bounds is not None else (low, high)
    if not finite(low) or not finite(high) or low >= high or (kind == "uv_vis" and low <= 0):
        raise ValueError("spectrum_bounds_invalid")
    x = np.linspace(low, high, samples)
    evaluated = EV_NM / x if kind == "uv_vis" and axis == "nm" else x
    y = np.zeros(samples)
    delta = np.empty_like(evaluated)
    gaussian = peak_shape == "gaussian"
    kernel_scale = math.sqrt(4 * math.log(2) / math.pi) / fwhm if gaussian else 2 / (math.pi * fwhm)
    for center, row in zip(centers, sticks, strict=True):
        np.subtract(evaluated, center, out=delta)
        np.divide(delta, fwhm, out=delta)
        np.square(delta, out=delta)
        if gaussian:
            np.multiply(delta, -4 * math.log(2), out=delta)
            np.exp(delta, out=delta)
            np.multiply(delta, kernel_scale, out=delta)
        else:
            np.multiply(delta, 4, out=delta)
            np.add(delta, 1, out=delta)
            np.divide(kernel_scale, delta, out=delta)
        np.multiply(delta, row["weight"], out=delta)
        np.add(y, delta, out=y)
        row["x"] = EV_NM / center if kind == "uv_vis" and axis == "nm" else center
    wavelength_view = None
    if kind == "uv_vis" and axis == "nm":
        if wavelength_density:
            y *= evaluated / x  # |dE/dλ| with E = hc/λ
            unit = "f/nm"
            wavelength_view = "oscillator strength density per nm"
        else:
            wavelength_view = "energy-domain ordinate evaluated at hc/lambda; no density Jacobian"
    divisor = float(y.max()) if normalize and y.max() > 0 else 1.0
    y /= divisor
    parameters = {"kind": kind, "axis": x_unit, "fwhm": fwhm, "peak_shape": peak_shape,
        "samples": samples, "bounds": [low, high], "normalize": normalize, "scale_factor": scale_factor,
        "laser_wavelength_nm": laser_wavelength_nm, "temperature_k": temperature_k,
        "activity_convention": activity_convention, "activity_laser_wavelength_nm": activity_laser_wavelength_nm}
    if wavelength_density:
        parameters["wavelength_density"] = True
    return {"status": "available", "points": [{"x": float(a), "y": float(b)} for a, b in zip(x, y, strict=True)],
        "source": document.get("source", {}), "engine": document.get("engine"),
        "stick_unit": {"ir": "km/mol", "raman": "relative Stokes intensity", "uv_vis": "f"}.get(kind, "sites"),
        "sticks": sticks, "omitted": omitted, "x_unit": x_unit, "y_unit": "relative" if normalize else unit,
        "fwhm_unit": "eV" if kind == "uv_vis" else x_unit, "normalization_divisor": divisor,
        "wavelength_view": wavelength_view,
        "parameters": parameters, "analysis_id":document["analysis_id"], "processing_id": identity([VERSION, document["analysis_id"], parameters])}


def mode_identity(data: dict[str, Any], binding: dict[str, Any]) -> str:
    """Bind the displayed eigenvector to the reviewed final geometry and source ordering."""
    index = binding["mode_index"]
    return identity(scientific_json([
        binding, data["atomnos"], data["atomcoords"][-1], data["vibfreqs"], data["vibdisps"][index],
    ]))


def checked_mode_document(document: dict[str, Any], parameters: dict[str, Any]) -> dict[str, Any]:
    """Only the display amplitude and animation length are editable in a pinned request."""
    binding = dict(parameters["mode_binding"])
    digest = binding.pop("displacement_digest")
    data = document["data"]
    index = binding["mode_index"]
    mapping = binding["atom_map"]
    source = document["source"]
    if (
        set(parameters) - {"mode_binding", "mode_index", "amplitude_angstrom", "frame_count"}
        or type(index) is not int or index != parameters["mode_index"]
        or not 0 <= index < len(data.get("vibfreqs", []))
        or len(data.get("vibdisps", [])) != len(data["vibfreqs"])
        or not data["vibfreqs"][index] == binding["frequency_cm1"] < 0
        or document["engine"] != binding["engine"]
        or any(binding[key] != source.get(key) for key in ("sha256", "path", "segment_index"))
        or any(type(i) is not int for i in mapping)
        or sorted(mapping) != list(range(len(data["atomnos"])))
        or digest != mode_identity(data, binding)
    ):
        raise ValueError("vibration_source_or_mode_mismatch")
    # Never mutate the cached source. The frame and displacement are mapped together.
    mapped = {**data, "atomnos": [data["atomnos"][i] for i in mapping],
              "atomcoords": [[data["atomcoords"][-1][i] for i in mapping]],
              "vibdisps": list(data["vibdisps"])}
    mapped["vibdisps"][index] = [data["vibdisps"][index][i] for i in mapping]
    if len(data.get("atommasses") or []) == len(mapping):
        mapped["atommasses"] = [data["atommasses"][i] for i in mapping]
    return {**document, "data": mapped, "source_atom_indices": mapping}


def _spectrum_mode(document: dict[str, Any], index: int) -> dict[str, Any]:
    data = document["data"]
    selected = dict(analysis_id=document["analysis_id"], mode_index=index, frequency_cm1=data["vibfreqs"][index])
    if "mode_indices" in data:
        selected["native_mode_index"] = data["mode_indices"][index]
    return selected


def link_spectrum_modes(document: dict[str, Any], path: str, spectrum: dict[str, Any]) -> None:
    """Reference saved displacement columns directly, never match by nearest peak."""
    data = document["data"]
    if not data.get("vibdisps"):
        if data.get("mode_displacement_issue"):
            spectrum["vibration_unavailable"] = data["mode_displacement_issue"]
        return
    if len(data["vibdisps"]) != len(data["vibfreqs"]):
        spectrum["vibration_unavailable"] = "mode_displacement_inventory_mismatch"
        return
    for stick in spectrum["sticks"]:
        index = stick["index"]
        if data["vibdisps"][index] is None:
            stick["vibration_unavailable"] = "missing_mode_displacement"
            continue
        stick["vibration_request"] = dict(
            operation="vibration", path=path, parameters=dict(
                mode_index=index, amplitude_angstrom=0.1, spectrum_selection=_spectrum_mode(document, index),
            ),
        )


def vibration_frames(document: dict[str, Any], *, mode_index: int, amplitude_angstrom: float,
    frame_count: int = 24, frame_index: int = -1, displacement_convention: str | None = None,
    spectrum_selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if type(frame_count) is not int or not 2 <= frame_count <= 360 or not finite(amplitude_angstrom) or amplitude_angstrom < 0:
        raise ValueError("invalid_vibration_amplitude_or_frame_count")
    data = document["data"]
    if type(mode_index) is not int or mode_index < 0:
        raise ValueError("zero_based_mode_index_required")
    freqs = data.get("vibfreqs", [])
    if mode_index >= len(freqs) or not finite(freqs[mode_index]):
        raise ValueError("printed_frequency_for_mode_required")
    if len(data.get("vibdisps") or []) != len(freqs):
        raise ValueError(data.get("mode_displacement_issue", "mode_displacement_inventory_mismatch"))
    if spectrum_selection is not None and (
        spectrum_selection != _spectrum_mode(document, mode_index) or frame_index != -1
    ):
        raise ValueError("spectrum_source_or_mode_mismatch")
    coordinates = np.asarray(data["atomcoords"][frame_index], dtype=float)
    vector = np.asarray(data["vibdisps"][mode_index], dtype=float)
    if vector.shape != coordinates.shape or coordinates.shape != (len(data["atomnos"]), 3):
        raise ValueError("mode_atom_inventory_mismatch")
    declared = data.get("displacement_convention")
    if displacement_convention is None:
        displacement_convention = declared if declared is not None else "cartesian"
    elif declared is not None and displacement_convention != declared:
        raise ValueError("mode_displacement_convention_conflict")
    masses = data.get("atommasses") or []
    if displacement_convention == "mass_weighted":
        weights = np.asarray(masses, dtype=float)
        if weights.shape != (len(coordinates),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("positive_atomic_masses_required")
        vector = vector / np.sqrt(weights[:, None])
    elif displacement_convention != "cartesian":
        raise ValueError("explicit_displacement_convention_required")
    norm = float(np.max(np.linalg.norm(vector, axis=1)))
    if not np.isfinite(vector).all() or not np.isfinite(coordinates).all() or not math.isfinite(norm) or norm <= 0:
        raise ValueError("finite_nonzero_mode_required")
    vector = vector / norm
    # Two sine samples at 0 and pi are both the equilibrium geometry.
    factors = [1., -1.] if frame_count == 2 else [math.sin(2 * math.pi * i / frame_count) for i in range(frame_count)]
    frames = [(coordinates + amplitude_angstrom * factor * vector).tolist() for factor in factors]
    squared = np.sum(vector ** 2, axis=1)
    fractions = squared / np.sum(squared)
    order = document.get("source_atom_indices", range(len(coordinates)))
    motion = [
        dict(atom_index=i, source_atom_index=order[i], atomic_number=number,
             mass_dalton=masses[i] if len(masses) == len(coordinates) and finite(masses[i]) and masses[i] > 0 else None,
             relative_motion=math.sqrt(float(squared[i])), cartesian_squared_fraction=float(fractions[i]),
             positive_displacement_angstrom=(amplitude_angstrom * vector[i]).tolist())
        for i, number in enumerate(data["atomnos"])
    ]
    return {"atomnos": data["atomnos"], "frames": frames, "unit": "angstrom", "mode_index": mode_index,
        "frequency_cm1": freqs[mode_index], "analysis_id": document["analysis_id"],
        "amplitude_angstrom": amplitude_angstrom, "displacement_convention": displacement_convention,
        "frame_index": frame_index % len(data["atomcoords"]),
        **({"task_id": document["source"]["task_id"]} if document.get("source", {}).get("task_id") else {}),
        "mode_motion": {
            "atoms": motion, "frame_factors": factors,
            "native_mode_index": data["mode_indices"][mode_index] if "mode_indices" in data else None,
            "displacement_convention_declared": declared,
            "interpretation": "squared Cartesian displacement fraction, not spectral intensity or kinetic energy",
            "zero_frequency": freqs[mode_index] == 0,
        },
        "normalization": "maximum Cartesian atom displacement equals requested amplitude"}


def saved_mode_source(document: dict[str, Any]) -> bool:
    source = document.get("source")
    if not isinstance(source, dict) or source.get("unit") != "angstrom":
        return False
    analysis, index = source.get("analysis_id"), source.get("mode_index")
    motion, frames = source.get("mode_motion"), document.get("frames")
    numbers = document.get("atomnos")
    return (
        isinstance(analysis, str) and analysis.startswith("analysis.") and type(index) is int and index >= 0
        and document.get("scene_id") == f"{analysis}.mode.{index}"
        and finite(source.get("frequency_cm1")) and isinstance(numbers, list) and bool(numbers)
        and source.get("atomnos") == numbers and isinstance(motion, dict)
        and isinstance(frames, list) and bool(frames) and isinstance(motion.get("frame_factors"), list)
        and len(motion["frame_factors"]) == len(frames) and isinstance(motion.get("atoms"), list)
        and len(motion["atoms"]) == len(numbers)
    )


def mode_scene_extxyz(document: dict[str, Any], indices: list[int]) -> bytes:
    """Round-trip scene coordinates and explicit masses without ASE's default 8-digit rounding."""
    import re

    from ase.data import chemical_symbols

    from .molecular_scene import MolecularScene
    from .project_structure_io import read_xyz_record

    if not saved_mode_source(document):
        raise ValueError("identified_angstrom_mode_scene_required")
    source = document["source"]
    motion = source["mode_motion"]
    if (not re.fullmatch(r"analysis\.[0-9a-f]{64}", source["analysis_id"])
            or not finite(source["amplitude_angstrom"]) or not all(map(finite, motion["frame_factors"]))):
        raise ValueError("invalid_mode_display_metadata")
    atoms = motion["atoms"]
    order = [record["source_atom_index"] for record in atoms]
    if (any(type(i) is not int for i in order) or sorted(order) != list(range(len(atoms)))
            or any(row["atom_index"] != i or row["atomic_number"] != document["atomnos"][i]
                   for i, row in enumerate(atoms))):
        raise ValueError("mode_motion_atom_mismatch")
    masses = [record.get("mass_dalton") for record in atoms]
    labelled = any(mass is not None for mass in masses)
    if labelled and not all(finite(mass) and mass > 0 for mass in masses):
        raise ValueError("incomplete_mode_atomic_masses")
    scene = MolecularScene.model_validate(document)
    properties = "species:S:1:pos:R:3:source_index:I:1" + (":masses:R:1" if labelled else "")
    images = []
    for i in indices:
        positions = scene.frames[i]
        fields = dict(
            Properties=properties, cc_analysis_id=source["analysis_id"], cc_mode_index=source["mode_index"],
            cc_frequency_cm1=source["frequency_cm1"], cc_frame_index=i,
            cc_display_amplitude_angstrom=source["amplitude_angstrom"],
            cc_frame_factor=motion["frame_factors"][i], cc_interpretation="display_offset_not_trajectory",
        )
        header = " ".join(f"{k}={v}" for k, v in fields.items())
        lines = [str(len(atoms)), header]
        for j, position in enumerate(positions):
            row = [chemical_symbols[scene.atomnos[j]], *map(str, position), str(order[j])]
            if labelled:
                row.append(str(masses[j]))
            lines.append(" ".join(row))
        image = ("\n".join(lines) + "\n").encode()
        restored, _ = read_xyz_record(image, 0)
        if (restored.numbers.tolist() != scene.atomnos or restored.positions.tolist() != positions
                or restored.arrays["source_index"].tolist() != order
                or (labelled and restored.get_masses().tolist() != masses)):
            raise ValueError("mode_frame_round_trip_mismatch")
        images.append(image)
    return b"".join(images)


def mode_view(document: dict[str, Any], digest: str, parameters: dict[str, Any]) -> dict[str, Any]:
    """Switch the displayed phase of a saved scene without re-importing or recomputing modes."""
    from ase.data import chemical_symbols

    from .molecular_scene import MolecularScene

    if (parameters.get("expected_sha256") != digest
            or parameters.keys() - {"expected_sha256", "frame_index", "selected_atoms", "measurements"}):
        raise ValueError("pinned_mode_scene_required")
    if not saved_mode_source(document):
        raise ValueError("identified_angstrom_mode_scene_required")
    scene = MolecularScene.model_validate(document)
    mode = scene.source["mode_motion"]
    index = parameters["frame_index"]
    if type(index) is not int or not 0 <= index < len(scene.frames):
        raise ValueError("mode_view_frame_out_of_range")
    view = scene.model_dump()
    view["frame_index"] = index
    if "measurements" in parameters:
        measurements = parameters["measurements"]
        if not isinstance(measurements, list) or any(
            not isinstance(group, list) or any(type(i) is not int for i in group) or len(set(group)) != len(group)
            for group in measurements
        ):
            raise ValueError("distinct_mode_measurement_indices_required")
        view["measurements"] = measurements
    if "selected_atoms" in parameters:
        selection = parameters["selected_atoms"]
        if (not isinstance(selection, list)
                or any(type(i) is not int or not 0 <= i < len(scene.atomnos) for i in selection)
                or len(set(selection)) != len(selection)):
            raise ValueError("distinct_mode_atom_indices_required")
        labels = {k: v for k, v in scene.atoms.labels.items() if k not in scene.atoms.selected_atoms}
        for i in selection:
            atom = mode["atoms"][i]
            fraction = atom["cartesian_squared_fraction"]
            if (atom["atom_index"] != i or atom["atomic_number"] != scene.atomnos[i]
                    or not finite(fraction) or not 0 <= fraction <= 1):
                raise ValueError("mode_motion_atom_mismatch")
            labels[i] = f"{chemical_symbols[scene.atomnos[i]]}[{i}] {fraction:.2%} |d|²"
        view["atoms"].update(selected_atoms=selection, labels=labels)
    return MolecularScene.model_validate(view).model_dump(mode="json")


def _internal_coordinate(atoms: Any, coordinate: list[int]) -> float | None:
    if any(type(i) is not int or not 0 <= i < len(atoms) for i in coordinate):
        raise ValueError("coordinate_atom_index_out_of_range")
    if len(coordinate) == 2:
        return float(atoms.get_distance(*coordinate))
    if len(coordinate) == 3:
        return float(atoms.get_angle(*coordinate))
    try:
        return float(atoms.get_dihedral(*coordinate))
    except ZeroDivisionError:
        return None


def _torsion_profile(rows, review, axis, directions):
    """Keep acquisition order and separate traverses, even at a shared turning point."""
    from .molecular_cycles import KJ_PER_HARTREE

    energies = [r["energy_hartree"] for r in rows]
    reference = min(energies)
    angles = [axis[0]]
    for i in range(len(directions)):
        angles.append(angles[-1] + (axis[i+1] - axis[i] + 180) % 360 - 180)
    for i, row in enumerate(rows):
        row.update(unwrapped_degree=angles[i],
                   above_sampled_minimum_kj_mol=(energies[i] - reference) * KJ_PER_HARTREE)
    branches = []
    for i, direction in enumerate(directions):
        if not direction:
            continue
        if not i or direction != directions[i-1]:
            branches.append(dict(direction="increasing" if direction > 0 else "decreasing",
                                 frame_indices=[i]))
        branches[-1]["frame_indices"].append(i+1)
    for branch in branches:
        values = [energies[i] for i in branch["frame_indices"]]
        branch["sampled_span_kj_mol"] = (max(values) - min(values)) * KJ_PER_HARTREE
    for peak in review["brackets"]:
        i = peak["peak"]["frame_index"]
        peak["rise_from_before_kj_mol"] = (energies[i] - peak["before"]["energy_hartree"]) * KJ_PER_HARTREE
        peak["rise_from_after_kj_mol"] = (energies[i] - peak["after"]["energy_hartree"]) * KJ_PER_HARTREE
        peak["suggested_midpoints_degree"] = [
            ((angles[i] + angles[j]) / 2 + 180) % 360 - 180 for j in (i-1, i+1)
        ]
    review.update(branches=branches, reference_hartree=reference,
                  scope="relaxed_scan_sampled_electronic_differences_only_not_ts_or_free_energy")


def _scan_brackets(rows, coordinate, scanned_atoms):
    """Walk downhill within one traverse, never across a reversal or a missing coordinate."""
    from itertools import pairwise

    axis = [r["coordinate"] for r in rows]
    dihedral = bool(coordinate and len(coordinate) == 4)
    if not coordinate:
        printed = [r.get("printed_scan_coordinates", {}) for r in rows]
        if len(printed[0]) != 1 or any(item.keys() != printed[0].keys() for item in printed):
            return {"status": "specify_coordinate_atoms", "brackets": []}
        label = next(iter(printed[0]))
        axis = [item[label] for item in printed]
        dihedral = label.startswith("D")
    else:
        label = "measured"
    torsion = dihedral and scanned_atoms and coordinate == scanned_atoms
    if torsion:
        if any(len(r["constraints"]) != 1 or r["constraints"][0].get("axis_review") != "within_0.1_degree"
               or r["constraints"][0].get("atom_indices") != scanned_atoms for r in rows):
            return dict(status="check_scan_axis_against_geometry", brackets=[])
        axis = [r["constraints"][0]["value"] for r in rows]
        label = rows[0]["constraints"][0]["label"]
    directions = []
    for a, b in pairwise(axis):
        delta = b - a if a is not None and b is not None else 0
        if dihedral:
            delta = (delta + 180) % 360 - 180
            if abs(delta) == 180:
                delta = 0
        directions.append(1 if delta > 1e-8 else -1 if delta < -1e-8 else 0)

    def sample(i):
        return {k: rows[i][k] for k in ("frame_index", "scan_point", "energy_hartree")} | {"axis": axis[i]}

    energy = [r["energy_hartree"] for r in rows]
    brackets = []
    for i in range(1, len(rows) - 1):
        direction = directions[i]
        if (not direction or directions[i-1] != direction
                or energy[i] <= max(energy[i-1], energy[i+1])):
            continue
        left = right = i
        while left and directions[left-1] == direction and energy[left-1] < energy[left]:
            left -= 1
        while right < len(directions) and directions[right] == direction and energy[right+1] < energy[right]:
            right += 1
        brackets.append(dict(peak=sample(i), before=sample(left), after=sample(right),
                             direction="increasing" if direction > 0 else "decreasing"))
    review = dict(status="sampled_only_not_transition_state_or_minima", axis=label, brackets=brackets)
    if torsion:
        _torsion_profile(rows, review, axis, directions)
    return review


def trajectory(document: dict[str, Any], *, coordinate: list[int] | None = None,
    contact_groups: list[list[int]] | None = None, contact_cutoff_angstrom: float | None = None,
    reference_energy_ev: float | None = None) -> dict[str, Any]:
    from ase import Atoms

    data = document["data"]
    frames, energies = data.get("atomcoords", []), data.get("scfenergies", [])
    scan = data.get("relaxed_scan_points") if document.get("source", {}).get("relaxed_scan") else None
    if scan:
        energies = data["scanenergies"]
        if len(scan) != len(frames) or len(energies) != len(frames):
            raise ValueError("scan_point_frame_count_mismatch")
        if coordinate is None and document["engine"] == "gaussian":
            coordinate = document["source"].get("scan_coordinate_atoms")
    if data.get("energy_scope") in ("qmmm","fragment_or_layer"):
        energies = []
    if contact_groups is not None or contact_cutoff_angstrom is not None:
        if (not finite(contact_cutoff_angstrom) or contact_cutoff_angstrom <= 0
            or not contact_groups or len(contact_groups) != 2
            or not all(isinstance(group, list) and group for group in contact_groups)):
            raise ValueError("two_contact_groups_and_positive_cutoff_required")
        indices = contact_groups[0] + contact_groups[1]
        if (any(type(i) is not int or not 0 <= i < len(data["atomnos"]) for i in indices)
            or len(set(indices)) != len(indices)):
            raise ValueError("distinct_in_range_contact_indices_required")
    if coordinate is not None and (len(coordinate) not in {2, 3, 4} or len(set(coordinate)) != len(coordinate)):
        raise ValueError("coordinate_requires_two_three_or_four_distinct_atom_indices")
    aligned = len(frames) == len(energies)
    reference = reference_energy_ev if reference_energy_ev is not None else energies[0] if energies else None
    rows = []
    for index, frame in enumerate(frames):
        atoms = Atoms(numbers=data["atomnos"], positions=frame)
        measured = _internal_coordinate(atoms, coordinate) if coordinate else None
        energy = energies[index] if aligned else None
        rows.append({"frame_index": index, "coordinates": frame, "energy_ev": energy,
            "relative_energy_ev": energy - reference if energy is not None and reference is not None else None,
            "coordinate": measured, "source_frame": index})
        if scan:
            point = scan[index]
            if "raw_hartree" in point:
                rows[-1].update(raw_hartree=point["raw_hartree"], printed_scan_coordinates=point["coordinates"])
            rows[-1].update(scan_point=point["point"], energy_hartree=point["energy_hartree"],
                            lowest_sampled=point["point"] in data["lowest_sampled_points"],
                            constraints=[])
            for constraint in point["constraints"]:
                sites = constraint.get("atom_indices", constraint["printed_atom_indices"])
                value = _internal_coordinate(atoms, sites)
                item = {**constraint, "measured": value}
                if constraint["kind"] == "dihedral" and document["engine"] == "gaussian":
                    delta = None if value is None else (value - constraint["value"] + 180) % 360 - 180
                    item.update(wrapped_delta_degree=delta,
                                axis_review="undefined" if delta is None else
                                "check_geometry" if abs(delta) > 0.1 else "within_0.1_degree")
                rows[-1]["constraints"].append(item)
        if contact_groups:
            from scipy.spatial import cKDTree

            left, right = contact_groups
            a, b = (cKDTree(atoms.positions[group]) for group in contact_groups)
            pairs = a.sparse_distance_matrix(b, contact_cutoff_angstrom, output_type="dict")
            rows[-1]["contacts"] = [{"atoms": [left[i], right[j]], "distance_angstrom": float(distance)}
                                    for (i, j), distance in sorted(pairs.items())]
    return {"frames": rows, "atomnos": data.get("atomnos"), "analysis_id": document["analysis_id"],
        **({"scan_peak_review": _scan_brackets(rows, coordinate, document["source"].get("scan_coordinate_atoms"))}
           if scan and document["engine"] == "gaussian" else {}),
        "energy_alignment": "one_to_one" if aligned else "unavailable; SCF/geometry counts differ",
        "reference_energy_ev": reference, "coordinate_atoms": coordinate,
        "coordinate_unit": "angstrom" if coordinate and len(coordinate) == 2 else "degree" if coordinate else None,
        **({"scan_source": {**document["source"], "engine": document["engine"],
                            "charge": data["charge"], "multiplicity": data["mult"],
                            "reference_origin": "first_sample" if reference_energy_ev is None else "user_ev"}}
           if scan else {}),
        "native_path": {key: data[key] for key in ("optstatus", "scanparm", "scanenergies", "scancoords") if key in data}}


def tables(document: dict[str, Any], *, qh_cutoff_cm1: float | None = None,
           rrho_confirmed: bool = False, exchange: dict | None = None,
           shielding_references_ppm: dict | None = None) -> dict[str, Any]:
    from .molecular_thermochemistry import entropy_floor, relative_exchange, thermal_reference

    data = document["data"]
    thermal = {key: data[key] for key in ("enthalpy", "freeenergy", "entropy", "zpve", "temperature", "pressure") if key in data}
    thermal.update(thermal_reference(data))
    if "electronic_energy_hartree" in thermal:
        electronic_hartree = thermal["electronic_energy_hartree"]
        for key in ("enthalpy", "freeenergy"):
            if finite(thermal.get(key)):
                thermal[key + "_correction_hartree"] = thermal[key] - electronic_hartree
    if qh_cutoff_cm1 is not None:
        thermal["quasi_harmonic"] = entropy_floor(data, qh_cutoff_cm1, rrho_confirmed)
    if exchange is not None:
        thermal["exchange"] = relative_exchange(document, **exchange)
    shifts = []
    if shielding_references_ppm is not None:
        from ase.data import chemical_symbols

        for index, tensor in data.get("nmrtensors", {}).items():
            atom = int(index)
            element = chemical_symbols[data["atomnos"][atom]]
            shielding = tensor.get("isotropic")
            reference = shielding_references_ppm.get(element)
            if not finite(shielding) or not finite(reference):
                raise ValueError("finite_shielding_and_element_reference_required")
            shifts.append({"atom_index": atom, "element": element, "reference_ppm": reference,
                           "shielding_ppm": shielding, "shift_ppm": reference - shielding})
        if not shifts:
            raise ValueError("nmr_isotropic_shieldings_required")
    return {"analysis_id": document["analysis_id"], "units": document["units"],
        "chemical_shifts": shifts,
        "energy_scope": data.get("energy_scope","molecular"),
        "printed_electronic": data.get("printed_electronic", {}),
        "electronic_energies_ev": {key: data[key] for key in ("scfenergies", "ccenergies", "mpenergies") if key in data},
        "scan": {key: data[key] for key in ("scannames", "scanparm", "scanenergies", "scancoords") if key in data},
        "atomic_properties": {key: data[key] for key in ("atomnos", "atomcharges", "atomspins", "moments", "nmrtensors", "nmrcouplingtensors") if key in data},
        "excited_states": [{"index": i, "root":i+1, "energy_cm1": energy, "energy_ev": energy * WAVENUMBER_EV,
            "wavelength_nm": EV_NM / (energy * WAVENUMBER_EV) if energy > 0 else None,
            **_state_annotations(data, i),
            **{key: data[key][i] for key in ("etoscs", "etdips", "etmagdips", "etrotats") if i < len(data.get(key, []))}}
            for i, energy in enumerate(data.get("etenergies", [])) if finite(energy) and energy>0],
        "thermochemistry": thermal,
        "convergence": {key: data[key] for key in ("scfvalues", "scftargets", "geovalues", "geotargets", "optstatus", "optdone") if key in data},
        "vibrations": {key: data[key] for key in ("vibfreqs", "vibirs", "vibramans", "vibdisps", "vibrmasses", "vibfconsts") if key in data}}
