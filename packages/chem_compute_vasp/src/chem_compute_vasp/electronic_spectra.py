"""Optical response, GW observations and Wannier interpolation inputs."""

import gzip
import math
import re
import zlib
from functools import lru_cache
from xml.etree import ElementTree as ET

GW_ALGORITHMS = {"g0w0", "gw0", "gw", "evgw0", "evgw", "qpgw0", "qpgw", "gw0r", "gwr", "g0w0r", "evgw0r"}
TENSOR_COMPONENTS = ("energy", "xx", "yy", "zz", "xy", "yz", "zx")
_BSE_CONTROLS = {"IBSE", "NBANDS", "NBANDSO", "NBANDSV", "OMEGAMAX", "ANTIRES", "LMODELHF"}
_OPTICS_CONTROLS = {"NBANDS", "NEDOS", "ISMEAR", "SIGMA", "CSHIFT", "OMEGAMAX", "ENCUTGW", "WPLASMAI"}
_SPIN_CONTROLS = {"ISPIN", "LSORBIT", "LNONCOLLINEAR"}


class ResponseTarget:
    """Retain only ALGO and a single requested dielectric tensor, even in large projected runs."""

    def __init__(self, response, *, transitions=False, capture_kpoints=False):
        self.response = response
        self.transitions = transitions
        self.algorithm = None
        self.version = None
        self.controls = {}
        self.settings = {}
        self.settings_by_scope = {}
        self.tensor = None
        self.geometry = {}
        self.capture_kpoints = capture_kpoints
        self.kpoints = []
        self.builder = None
        self.depth = 0
        self.rows = 0
        self.scope = []
        self.separators = []

    def start(self, tag, attrs):
        self.scope.append(tag)
        if self.scope[0] != "modeling":
            raise ValueError("vasp_modeling_xml_required")
        if tag == "separator":
            self.separators.append(attrs.get("name", "unnamed"))
        if len(self.scope) > 128:
            raise ValueError("response_xml_depth_limit")
        if not self.depth:
            name = attrs.get("name")
            geometry_section = not self.transitions and (
                (self.scope == ["modeling", "atominfo", "array"] and name == "atoms")
                or (self.scope == ["modeling", "structure"] and name == "finalpos")
            )
            kpoint_section = (
                self.capture_kpoints and name == "kpointlist" and self.scope == ["modeling", "kpoints", "varray"]
            )
            requested = (
                tag == "varray" and attrs.get("name") == "opticaltransitions"
                if self.transitions
                else tag == "dielectricfunction"
                and self.response in (None, attrs.get("comment", "unnamed"))
            )
            if requested:
                if self.tensor is not None:
                    raise ValueError(
                        "multiple_optical_transition_tables"
                        if self.transitions
                        else "select_one_dielectric_response_by_comment"
                    )
            elif not geometry_section and not kpoint_section and (tag != "i" or (name not in {"ALGO", "LOPTICS", "LEPSILON", "LCALCEPS"} and not (
                (self.scope == ["modeling", "generator", "i"] and name == "version")
                or (self.scope[1:2] == ["parameters"] and name in (
                    _SPIN_CONTROLS | (_BSE_CONTROLS if self.transitions else _OPTICS_CONTROLS)
                ))
            ))):
                return
            self.builder = ET.TreeBuilder()
        if tag in {"v", "r"}:
            self.rows += 1
            if self.rows > 100000:
                raise ValueError("optical_response_row_limit")
        self.builder.start(tag, attrs)
        self.depth += 1

    def data(self, text):
        if self.depth:
            self.builder.data(text)

    def end(self, tag):
        self.scope.pop()
        if tag == "separator":
            self.separators.pop()
        if self.depth:
            self.builder.end(tag)
            self.depth -= 1
            if not self.depth:
                node = self.builder.close()
                self.builder = None
                if tag == "i":
                    value = re.split(r"[!#]", node.text or "", maxsplit=1)[0].strip()
                    flag = node.attrib["name"]
                    if flag == "ALGO":
                        if self.algorithm is not None and value.casefold() != self.algorithm.casefold():
                            raise ValueError("conflicting_optical_algorithm")
                        self.algorithm = value
                    elif flag == "version":
                        self.version = value
                    elif flag in _BSE_CONTROLS | _OPTICS_CONTROLS | _SPIN_CONTROLS:
                        section = "/".join(self.separators)
                        scoped = self.settings_by_scope.setdefault(flag, {})
                        if scoped.setdefault(section, value) != value:
                            raise ValueError("conflicting_response_parameter:" + flag)
                        distinct = set(scoped.values())
                        if len(distinct) == 1:
                            self.settings[flag] = value
                        else:
                            self.settings.pop(flag, None)
                            self.settings.update({f"{name}/{flag}": v for name, v in scoped.items()})
                    else:
                        logical = value.lower().strip(".")
                        if logical not in {"t", "f", "true", "false"}:
                            raise ValueError("invalid_optical_flag:" + flag)
                        enabled = logical.startswith("t")
                        if flag in self.controls and self.controls[flag] != enabled:
                            raise ValueError("conflicting_optical_flag:" + flag)
                        self.controls[flag] = enabled
                elif tag == "array":
                    self.geometry["species"] = [(row.findtext("c") or "").strip() for row in node.findall("set/rc")]
                elif self.capture_kpoints and node.get("name") == "kpointlist":
                    if self.kpoints:
                        raise ValueError("multiple_bse_kpoint_tables")
                    self.kpoints = [[float(value) for value in row.text.split()] for row in node.findall("v")]
                elif tag == "structure":
                    for key, xpath in (
                        ("cell", "crystal/varray[@name='basis']/v"), ("positions", "varray[@name='positions']/v"),
                    ):
                        self.geometry[key] = [(row.text or "").split() for row in node.findall(xpath)]
                else:
                    self.tensor = node


@lru_cache(maxsize=4)
def dielectric_tables(path, stamp, response):
    import numpy as np

    from chem_compute_vasp.electronic_descriptors import unchanged

    target = ResponseTarget(response)
    read_response(path, target)
    unchanged([(path, stamp)])
    node = target.tensor
    if node is None:
        raise ValueError("select_one_dielectric_response_by_comment")
    label = node.get("comment", "unnamed")
    pair = []
    for part in ("real", "imag"):
        fields = [(v.text or "").strip().lower() for v in node.findall(part + "/array/field")]
        fields = [{"yx": "xy", "zy": "yz", "xz": "zx"}.get(field, field) for field in fields]
        if fields and (len(fields) != len(TENSOR_COMPONENTS) or set(fields) != set(TENSOR_COMPONENTS)):
            raise ValueError("invalid_dielectric_tensor_columns")
        rows = node.findall(part + "/array/set/r")
        if not 2 <= len(rows) <= 50000:
            raise ValueError("dielectric_grid_missing_or_large")
        table = np.asarray([r.text.split() for r in rows], float)
        if table.shape[1] != 7 or not np.isfinite(table).all():
            raise ValueError("six_component_symmetric_tensor_required")
        pair.append(table[:, [fields.index(field) for field in TENSOR_COMPONENTS]] if fields else table)
    real, imag = pair
    energy = real[:, 0]
    if energy[0] < 0 or not np.all(np.diff(energy) > 0) or not np.array_equal(energy, imag[:, 0]):
        raise ValueError("dielectric_grid_mismatch")
    return target.algorithm, label, target.controls, target.settings, target.version, target.geometry, real, imag


def read_response(path, target):
    from chem_compute_vasp.electronic_field import MAX_EXPANDED_BYTES

    compressed = path.suffix.lower() == ".gz"
    parser = ET.XMLParser(target=target)
    expanded = 0
    try:
        with (gzip.open(path, "rb") if compressed else path.open("rb")) as stream:
            while block := stream.read(65536):
                expanded += len(block)
                if expanded > MAX_EXPANDED_BYTES:
                    raise ValueError("expanded_xml_byte_limit")
                parser.feed(block)
        parser.close()
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError("compressed_xml_corrupt_or_truncated") from exc


def optical_method(algorithm, controls):
    algo = (algorithm or "").lower()
    if algo == "bse":
        return "bethe_salpeter"
    if algo in {"tddft", "tdhf", "timeev"}:
        return "time_dependent_response"
    if algo in GW_ALGORITHMS:
        return "gw_run_response_unspecified"
    if algo in {"chi", "acfdt", "rpa", "acfdtr", "rpar", "crpa"}:
        return "many_body_response_unspecified"
    minimization = {
        "normal", "fast", "veryfast", "exact", "subrot", "all", "conjugate", "damped", "eigenval", "none", "nothing",
    }
    if algo in minimization and controls.get("LOPTICS") and not (controls.get("LEPSILON") or controls.get("LCALCEPS")):
        return "independent_particle"
    return "unverified"


def optical_source(path, item, cache):
    import json

    import numpy as np

    from chem_compute_vasp.electronic_descriptors import file_stamp, unchanged

    stamp = file_stamp(path)
    response = item.get("response")
    if cache is None:
        return dielectric_tables(path, stamp, response)

    def read():
        *metadata, real, imag = dielectric_tables(path, stamp, response)
        return json.dumps([*metadata, real.tolist(), imag.tolist()], allow_nan=False)

    key = ["dielectric_tables.v7", path.suffix.lower(), item["source_sha256"].lower(), response]
    *metadata, real, imag = json.loads(cache.get(key, read))
    unchanged([(path, stamp)])
    return (*metadata, np.asarray(real), np.asarray(imag))


def paired_optics(path, item, cache, weights, geometry, family, label, lo, hi, energy, epsilon, settings):
    import numpy as np
    from pymatgen.core import Lattice
    from scipy.integrate import trapezoid

    reference = item["optical_reference"]
    algorithm, other_label, controls, other_settings, version, other_geometry, real, imag = optical_source(
        path, reference, cache,
    )
    if family != "bethe_salpeter" or optical_method(algorithm, controls) != "independent_particle":
        raise ValueError("bse_and_independent_particle_spectra_required")
    if label != other_label:
        raise ValueError("optical_pair_response_convention_mismatch")
    for flag in _SPIN_CONTROLS & (settings.keys() | other_settings.keys()):
        left, right = settings.get(flag), other_settings.get(flag)
        if (left is None) != (right is None):
            raise ValueError("optical_pair_spin_setting_unverified")
        if left is not None and left.casefold() != right.casefold():
            raise ValueError("optical_pair_spin_setting_mismatch")
    species = geometry.get("species")
    if not species or species != other_geometry.get("species") or not all(species):
        raise ValueError("optical_pair_ordered_species_unverified")
    cell, other_cell = (np.asarray(g.get("cell", []), float) for g in (geometry, other_geometry))
    positions, other_positions = (np.asarray(g.get("positions", []), float) for g in (geometry, other_geometry))
    if (
        cell.shape != (3, 3) or other_cell.shape != cell.shape
        or positions.shape != (len(species), 3) or other_positions.shape != positions.shape
        or not all(np.isfinite(v).all() for v in (cell, other_cell, positions, other_positions))
        or abs(np.linalg.det(cell)) <= 1e-12
        or not np.allclose(cell, other_cell, atol=1e-5, rtol=0)
    ):
        raise ValueError("optical_pair_cell_or_positions_unverified")
    lattice = Lattice(cell)
    if any(lattice.get_distance_and_image(left, right)[0] > 1e-5 for left, right in zip(positions, other_positions, strict=True)):
        raise ValueError("optical_pair_positions_mismatch")
    axis = real[:, 0]
    if not axis[0] <= lo < hi <= axis[-1]:
        raise ValueError("independent_particle_window_outside_grid")
    if "max_photon_step_ev" in item and np.diff(axis)[(axis[:-1] < hi) & (axis[1:] > lo)].max() > item["max_photon_step_ev"]:
        raise ValueError("independent_particle_frequency_segment_exceeds_requested_step")
    knots = np.unique(np.r_[lo, energy[(energy > lo) & (energy < hi)], axis[(axis > lo) & (axis < hi)], hi])
    ips = np.interp(knots, axis, imag[:, 1:] @ weights)
    bse_values = np.interp(knots, energy, epsilon.imag)
    return {
        "reference_source": reference, "reference_vasp_version": version, "same_ordered_geometry": True,
        "window_ev": [lo, hi], "points": len(knots),
        "bse_epsilon_imag_integral_ev": float(trapezoid(bse_values, knots)),
        "independent_particle_epsilon_imag_integral_ev": float(trapezoid(ips, knots)),
        "difference_integral_ev": float(trapezoid(bse_values - ips, knots)),
        "effective_parameter_differences": {
            key: [settings.get(key), other_settings.get(key)]
            for key in sorted(settings.keys() | other_settings.keys()) if settings.get(key) != other_settings.get(key)
        },
        "matched_convergence_verified": False,
        "binding_energy_ev": None,
    }


def optics(path, item, *, cache=None):
    import numpy as np
    from scipy.constants import c, electron_volt, hbar

    direction = np.asarray(item["polarization"], float)
    scale = float(np.max(np.abs(direction))) if direction.shape == (3,) else 0
    if not math.isfinite(scale) or not scale:
        raise ValueError("nonzero_polarization_required")
    direction = direction / scale
    x, y, z = direction / np.linalg.norm(direction)
    weights = np.array([x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * z * x])
    algorithm, label, controls, settings, version, geometry, real, imag = optical_source(path, item, cache)
    energy = real[:, 0]
    epsilon = real[:, 1:] @ weights + 1j * (imag[:, 1:] @ weights)
    window = item.get("photon_window_ev")
    lo, hi = window if window is not None else (energy[0], energy[-1])
    if not energy[0] <= lo < hi <= energy[-1]:
        raise ValueError("dielectric_window_outside_grid")
    segments = np.diff(energy)[(energy[:-1] < hi) & (energy[1:] > lo)]
    maximum_step = float(segments.max())
    allowed_step = item.get("max_photon_step_ev")
    if allowed_step is not None and maximum_step > allowed_step:
        raise ValueError("dielectric_frequency_segment_exceeds_requested_step")
    issues = {}
    constants = None
    if "optical_constants" in item:
        from chem_compute_vasp.electronic_optical_constants import optical_constants

        constants = optical_constants(
            energy, real[:, 1:], imag[:, 1:], np.array([x, y, z]), geometry, item["optical_constants"], (lo, hi),
        )
    if item.get("optical_regime") == "metal":
        issues["static_limit"] = "metallic_static_dielectric_limit_not_finite"
    family = optical_method(algorithm, controls)
    pair = None
    if "optical_reference" in item:
        from pathlib import Path

        pair = paired_optics(
            Path(item["optical_reference"]["path"]), item, cache, weights, geometry, family,
            label, lo, hi, energy, epsilon, settings,
        )
    zero_sample = energy[0] == 0
    static_real = float(epsilon.real[0]) if zero_sample and not issues else None
    spectral_weight = None
    if window is not None:
        from scipy.integrate import trapezoid

        knots = np.r_[lo, energy[(energy > lo) & (energy < hi)], hi]
        loss = np.interp(knots, energy, epsilon.imag)
        spectral_weight = {
            "window_ev": window, "loss_integral_ev": float(trapezoid(loss, knots)),
            "has_negative_loss": bool((loss < 0).any()),
        }
        keep = (energy >= lo) & (energy <= hi)
        energy, real, imag, epsilon = energy[keep], real[keep], imag[keep], epsilon[keep]
    alpha = 2 * energy * electron_volt * np.sqrt(epsilon).imag / (hbar * c * 100)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        longitudinal_loss = (-1 / epsilon).imag
    return {
        "algorithm": algorithm,
        "vasp_version": version,
        "convergence_status": {"electronic": "not_assessed", "ionic": "not_assessed"},
        "scientific_qualification": "not_established",
        "effective_optical_parameters_as_stored": settings,
        "method_evidence": {"response_family": family, "flags": controls},
        "response": label,
        "energy_reference": "photon",
        **({"optical_constants": constants} if constants is not None else {}),
        "unit_vector": [x, y, z],
        "photon_ev": energy.tolist(),
        "tensor_order": list(TENSOR_COMPONENTS[1:]),
        "tensor_basis": "cartesian",
        "dielectric_unit": "1",
        "energy_grid": {"maximum_step_in_window_ev": maximum_step},
        "static_limit": {
            "status": "unavailable" if issues else "zero_frequency_sample" if zero_sample else "not_reported",
            "projected_real": static_real,
        },
        "issues": issues,
        **({"independent_particle_comparison": pair} if pair else {}),
        "real": real[:, 1:].tolist(),
        "imag": imag[:, 1:].tolist(),
        "epsilon_real": epsilon.real.tolist(),
        "epsilon_imag": epsilon.imag.tolist(),
        "longitudinal_loss": [
            float(value) if math.isfinite(value) else None for value in longitudinal_loss
        ],
        "absorption_cm_inverse": [
            float(a) if im >= 0 else None for a, im in zip(alpha, epsilon.imag, strict=True)
        ],
        "negative_loss_points": int((epsilon.imag < 0).sum()),
        "points": len(energy),
        **({"spectral_weight": spectral_weight} if window is not None else {}),
        "assumptions": "bulk nonmagnetic medium, scalar e^T epsilon e; physical absorption for a transverse principal polarization only",
    }


def _same_grid_qp_gap(target, reference):
    from collections import defaultdict
    from pathlib import Path

    import numpy as np

    if target.algorithm.casefold() != "bse":
        raise ValueError("direct_gap_gw_requires_bse_method")
    if any(target.settings.get(name, "").casefold().strip(".") not in {"f", "false"}
           for name in ("LSORBIT", "LNONCOLLINEAR")):
        raise ValueError("bse_gw_pair_requires_explicit_collinear_spin")
    spin = target.settings.get("ISPIN")
    if spin not in {"1", "2"}:
        raise ValueError("bse_gw_pair_spin_unverified")
    qp = gw(Path(reference["path"]), {"gw_iteration": reference.get("gw_iteration")})
    method = qp["method_evidence"]
    if method["family"] != "gw" or qp["spin_evidence"]["issues"] or qp["reported_controls"].get("ISPIN") != int(spin):
        raise ValueError("bse_gw_pair_method_or_spin_mismatch")
    if any(qp["reported_controls"].get(name) is not False for name in ("LSORBIT", "LNONCOLLINEAR")):
        raise ValueError("bse_gw_pair_requires_explicit_collinear_spin")
    kpoints = np.asarray(target.kpoints)
    if kpoints.ndim != 2 or kpoints.shape[1] != 3 or not len(kpoints) or not np.isfinite(kpoints).all():
        raise ValueError("bse_gw_pair_kpoint_grid_missing")
    if qp["reported_controls"].get("NKPTS") != len(kpoints):
        raise ValueError("bse_gw_pair_kpoint_count_mismatch")
    expected_spin = {1, 2} if spin == "2" else {None}
    actual_spin = {block["spin"] for block in qp["kpoint_blocks"]}
    if spin == "1" and actual_spin == {1}:
        expected_spin = {1}
    if len(qp["kpoint_blocks"]) != len(kpoints) * len(expected_spin) or actual_spin != expected_spin:
        raise ValueError("bse_gw_pair_kpoint_coverage_incomplete")
    for block in qp["kpoint_blocks"]:
        index = block["kpoint"] - 1
        observed = block["coordinate_as_stored"]
        if not 0 <= index < len(kpoints) or observed is None:
            raise ValueError("bse_gw_pair_kpoint_unverified")
        delta = np.asarray(observed) - kpoints[index]
        if not np.allclose(delta, np.rint(delta), rtol=0, atol=1e-5):
            raise ValueError("bse_gw_pair_kpoint_mismatch")
    states = defaultdict(lambda: ([], []))
    full = 2 if spin == "1" else 1
    for row in qp["quasiparticles"]:
        occupied, empty = states[row["spin"], row["kpoint"]]
        occupation = row.get("occupation_as_stored")
        if occupation is None:
            raise ValueError("bse_gw_pair_qp_occupations_missing")
        if math.isclose(occupation, full, abs_tol=1e-4):
            occupied.append(row["qp_ev"])
        elif abs(occupation) <= 1e-4:
            empty.append(row["qp_ev"])
        else:
            raise ValueError("bse_gw_pair_partial_occupations")
    if any(not occupied or not empty for occupied, empty in states.values()):
        raise ValueError("bse_gw_pair_qp_edges_incomplete")
    gap, (channel, index) = min(
        ((min(empty) - max(occupied), key) for key, (occupied, empty) in states.items()), key=lambda row: row[0],
    )
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError("bse_gw_pair_positive_direct_gap_required")
    return {
        "kind": "sampled_same_spin_gw_direct_gap", "direct_gap_ev": gap, "source_sha256": reference["source_sha256"],
        "matched_kpoints": len(kpoints), "spin": channel, "kpoint_1based": index,
        "gw_iteration": method["iteration"], "geometry_pairing": "caller_declared",
        "convergence_status": "not_assessed",
    }


def bse(path, item):
    """Read explicitly method-bound discrete excitations as printed by VASP."""
    target = ResponseTarget(None, transitions=True, capture_kpoints="direct_gap_gw" in item)
    read_response(path, target)
    if target.algorithm is None or target.algorithm.lower() not in {"bse", "tddft", "tdhf"}:
        raise ValueError("bse_or_time_dependent_algorithm_not_verified")
    if target.tensor is None:
        raise ValueError("discrete_optical_transitions_missing")
    transitions = []
    for index, row in enumerate(target.tensor.findall("v"), 1):
        energy, strength = [float(value) for value in row.text.split()]
        if not math.isfinite(energy) or not math.isfinite(strength):
            raise ValueError("nonfinite_optical_transition")
        transitions.append(
            {"state": index, "energy_ev": energy, "oscillator_strength_as_stored": strength}
        )
    if not transitions:
        raise ValueError("discrete_optical_transitions_missing")
    direct_gap = item.get("direct_gap_ev")
    evidence = None
    issues = {}
    if reference := item.get("direct_gap_gw"):
        if direct_gap is not None or "direct_gap_source" in item:
            raise ValueError("select_one_bse_direct_gap_reference")
        try:
            evidence = _same_grid_qp_gap(target, reference)
            direct_gap = evidence["direct_gap_ev"]
        except (OSError, ValueError) as exc:
            issues["direct_gap_gw"] = str(exc)[:160]
    lowest = min(v["energy_ev"] for v in transitions)
    binding_energy = None
    if direct_gap is not None:
        if evidence is None and "direct_gap_source" not in item:
            raise ValueError("direct_gap_source_required")
        if evidence is not None and lowest <= 0:
            issues["binding_energy"] = "nonpositive_reported_bse_transition"
        elif direct_gap < lowest:
            if evidence is None:
                raise ValueError("bse_transition_above_direct_gap_required")
            issues["binding_energy"] = "no_reported_transition_below_sampled_direct_gap"
        else:
            binding_energy = direct_gap - lowest
    bright = {}
    if "bright_strength_min" in item:
        threshold = item["bright_strength_min"]
        bright_energy = min((row["energy_ev"] for row in transitions
                             if row["oscillator_strength_as_stored"] > threshold and row["energy_ev"] > 0), default=None)
        bright = {
            "bright_strength_min_as_stored": threshold, "lowest_bright_transition_ev": bright_energy,
            "bright_binding_energy_ev": (
                direct_gap - bright_energy if binding_energy is not None and bright_energy is not None
                and bright_energy <= direct_gap else None
            ),
        }
    return {
        "algorithm": target.algorithm,
        "vasp_version": target.version,
        "convergence_status": {"electronic": "not_assessed", "optical_basis": "not_assessed"},
        "scientific_qualification": "not_established",
        "method_evidence": {
            "family": optical_method(target.algorithm, {}),
            "effective_parameters_as_stored": target.settings,
        },
        "energy_reference": "excitation_energy",
        "points": len(transitions),
        "transitions": transitions,
        "lowest_reported_transition_ev": lowest,
        "nonpositive_transition_count": sum(v["energy_ev"] <= 0 for v in transitions),
        "optical_gap_ev": direct_gap,
        "binding_energy_ev": binding_energy,
        "direct_gap_source": item.get("direct_gap_source"),
        "direct_gap_evidence": evidence,
        "binding_energy_status": (
            "unavailable" if binding_energy is None else
            "sampled_qp_gap_difference" if evidence else "caller_declared_gap_difference"
        ),
        **({"response_status": "partial", "issues": issues} if issues else {}),
        **bright,
    }


def gw(path, item):
    from chem_compute_vasp.electronic_field import open_grid
    from chem_compute_vasp.electronic_native import MAX_LINE_BYTES, numbers

    points = []
    blocks = {}
    block_coordinates = {}
    iteration_records = set()
    requested_iteration = item.get("gw_iteration")
    k = spin = coordinates = header = active = algorithm = iteration = version = base_column = None
    last_index = None
    controls = {}
    with open_grid(path) as stream:
        while raw := stream.readline(MAX_LINE_BYTES + 1):
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError("qp_line_byte_limit")
            line = raw.decode(errors="replace")
            if match := re.match(r"\s*vasp\.([\d.]+[a-z]?)\b", line, re.I):
                if version is not None and version != match[1]:
                    raise ValueError("conflicting_gw_version")
                version = match[1]
            if match := re.match(r"\s*ALGO\s*=\s*([a-zA-Z0-9]+)\b", line, re.I):
                found = match[1]
                if algorithm is not None and algorithm.lower() != found.lower():
                    raise ValueError("conflicting_gw_algorithm")
                algorithm = found
            for name, raw_value in re.findall(
                r"\b(NELMGW|NELM|NBANDS|NBANDSGW|NOMEGA|ENCUTGW|ISPIN|NKPTS)\s*=\s*([\d.EeDd+-]+)", line,
            ):
                value = numbers([raw_value])[0]
                if controls.setdefault(name, value) != value:
                    raise ValueError("conflicting_gw_parameter:" + name)
            for name, logical in re.findall(r"\b(LSORBIT|LNONCOLLINEAR)\s*=\s*(\.?TRUE\.?|\.?FALSE\.?|[TF])\b", line, re.I):
                name = name.upper()
                enabled = logical.lstrip(".").casefold().startswith("t")
                if controls.setdefault(name, enabled) != enabled:
                    raise ValueError("conflicting_gw_parameter:" + name)
            if match := re.match(r"\s*QP shifts .*?\biteration\s+(\d+)\b", line, re.I):
                iteration = int(match[1])
                active = k = spin = coordinates = None
            if match := re.search(r"spin component\s+(\d+)", line, re.I):
                spin = int(match[1])
                k = active = None
            if match := re.match(r"\s*k-point\s+(\d+)\s*:\s*(.*)", line, re.I):
                k = int(match[1])
                coordinates = match[2].split()[:3]
                active = None
            fields = line.split()
            if fields[:2] == ["band", "No."] and "QP-energies" in fields:
                if requested_iteration is not None and iteration != requested_iteration:
                    continue
                if len(fields) >= 4 and fields[2] == "old" and fields[3] in {"QP-enery", "QP-energy"}:
                    fields[2:4] = ["previous-QP-energies"]
                if not k or len(fields) < 4 or len(fields) != len(set(fields)) or fields[2] not in {
                    "KS-energies", "DFT-energies", "previous-QP-energies",
                } or fields[3] != "QP-energies":
                    raise ValueError("unsupported_qp_header")
                if (spin, k) in blocks:
                    raise ValueError("repeated_qp_table_select_one_run")
                if header is not None and fields != header:
                    raise ValueError("qp_header_mismatch")
                header = fields
                base_column = header[2]
                active = blocks[spin, k] = []
                last_index = None
                block_coordinates[spin, k] = numbers(coordinates) if coordinates and len(coordinates) == 3 else None
                iteration_records.add(iteration)
                continue
            if active is None or (not fields and not active):
                continue
            if not fields or not fields[0].isdigit():
                active = None
                continue
            band = int(fields[0])
            if band < 1 or (last_index is not None and band != last_index + 1):
                raise ValueError("qp_band_order_mismatch")
            if len(fields) != len(header) - 1 or len(points) >= 100000:
                raise ValueError("qp_table_invalid_or_large")
            values = dict(zip(header[2:], numbers(fields[1:]), strict=True))
            baseline, qp = values[base_column], values["QP-energies"]
            correction = qp - baseline
            if not math.isfinite(correction):
                raise ValueError("nonfinite_qp_correction")
            active.append(band)
            last_index = band
            points.append({
                "spin": spin, "kpoint": k, "band": band,
                "ks_ev": baseline if base_column != "previous-QP-energies" else None,
                "baseline_energy_ev": baseline, "qp_ev": qp, "correction_ev": correction,
                **({"renormalization_factor": values["Z"]} if "Z" in values else {}),
                **({"occupation_as_stored": values["occupation"]} if "occupation" in values else {}),
            })
    if not points:
        raise ValueError("requested_gw_iteration_missing" if requested_iteration is not None else "qp_table_missing")
    if len({tuple(bands) for bands in blocks.values()}) != 1 or any(
        not block for block in blocks.values()
    ):
        raise ValueError("incomplete_qp_blocks")
    channel_ids = {spin for spin, _ in blocks}
    if channel_ids not in ({None}, {1}, {2}, {1, 2}):
        raise ValueError("inconsistent_qp_spin_labels")
    spin_issues = []
    if controls.get("ISPIN") == 2 and channel_ids != {1, 2}:
        spin_issues.append("collinear_qp_spin_coverage_incomplete")
    if controls.get("ISPIN") == 1 and 2 in channel_ids:
        raise ValueError("qp_spin_channel_conflicts_with_ispin")
    if channel_ids == {1, 2}:
        up = {k: position for (spin, k), position in block_coordinates.items() if spin == 1}
        down = {k: position for (spin, k), position in block_coordinates.items() if spin == 2}
        if up.keys() != down.keys() or any(
            up[k] is None or down[k] is None or any(
                not math.isclose(a - b, round(a - b), abs_tol=1e-6, rel_tol=0)
                for a, b in zip(up[k], down[k], strict=True)
            )
            for k in up.keys() & down.keys()
        ):
            spin_issues.append("collinear_qp_kpoint_grids_unmatched")
    if len(iteration_records) > 1:
        raise ValueError("mixed_gw_iterations")
    selected_iteration = next(iter(iteration_records))
    baseline_kind = (
        "reported_dft" if base_column == "DFT-energies"
        else "previous_qp" if base_column == "previous-QP-energies"
        else "reported_ks_column"
    )
    return {
        "method_evidence": {
            "algorithm": algorithm,
            "family": "gw" if (algorithm or "").lower() in GW_ALGORITHMS else "unverified",
            "iteration": selected_iteration,
        },
        "vasp_version": version,
        "convergence_status": {"electronic": "not_assessed", "qp_coverage": "not_assessed"},
        "scientific_qualification": "not_established",
        "reported_controls": controls,
        "spin_evidence": {
            "printed_channels": sorted(v for v in channel_ids if v is not None),
            "declared_ispin": controls.get("ISPIN"),
            "issues": spin_issues,
        },
        **({"response_status": "partial"} if spin_issues else {}),
        "correction_reference": baseline_kind,
        "quasiparticles": points,
        "kpoint_blocks": [
            {"spin": spin, "kpoint": k, "coordinate_as_stored": coords}
            for (spin, k), coords in block_coordinates.items()
        ],
        "points": len(points),
        "reference": "OUTCAR as stored",
        "gap_ev": None,
        "coverage_verified": False,
        "parsed_blocks": len(blocks),
        "parsed_band_range_1based": [points[0]["band"], next(iter(blocks.values()))[-1]],
    }


def wannier(path, item):
    table = []
    with path.open() as stream:
        for index, line in enumerate(stream):
            n, k, value = line.split()
            if int(k) == len(table) + 1:
                table.append([])
            if not table or int(k) != len(table) or int(n) != len(table[-1]) + 1 or index >= 250000:
                raise ValueError("wannier_band_order_or_size")
            energy = float(value.replace("D", "E").replace("d", "e"))
            if not math.isfinite(energy):
                raise ValueError("nonfinite_wannier_eig")
            table[-1].append(energy)
    if not table or len({len(r) for r in table}) != 1:
        raise ValueError("incomplete_wannier_eig")
    return {
        "eigenvalues_ev": table,
        "nbands": len(table[0]),
        "nkpoints": len(table),
        "reference": "as stored",
        "gap_ev": None,
    }


def wannier_inputs(files, num_wann, num_bands=None):
    """Check formatted .eig, .amn and .mmn dimensions and row completeness."""
    eig = wannier(files["eig"], {})
    bands, kpoints = eig["nbands"], eig["nkpoints"]
    if not num_wann or not 1 <= num_wann <= bands or num_bands not in (None, bands):
        raise ValueError("wannier_win_band_dimensions_mismatch")

    def dimensions(stream):
        next(stream, "")
        return tuple(map(int, next(stream, "").split()))

    def complex_pair(fields):
        return len(fields) == 2 and all(
            math.isfinite(float(token.upper().replace("D", "E"))) for token in fields
        )

    with files["amn"].open(encoding="utf-8") as stream:
        if dimensions(stream) != (bands, kpoints, num_wann):
            raise ValueError("wannier_amn_dimensions_mismatch")
        projection_count = bands * kpoints * num_wann
        if projection_count > 10_000_000:
            raise ValueError("wannier_projection_count_limit")
        seen = bytearray(projection_count)
        parsed = 0
        for line in stream:
            row = line.split()
            if len(row) != 5 or not complex_pair(row[3:]):
                raise ValueError("invalid_wannier_amn_row")
            band, orbital, kpoint = map(int, row[:3])
            if not (1 <= band <= bands and 1 <= orbital <= num_wann and 1 <= kpoint <= kpoints):
                raise ValueError("invalid_or_repeated_wannier_projection_index")
            offset = ((kpoint - 1) * num_wann + orbital - 1) * bands + band - 1
            if seen[offset]:
                raise ValueError("invalid_or_repeated_wannier_projection_index")
            seen[offset] = 1
            parsed += 1
        if parsed != projection_count:
            raise ValueError("incomplete_wannier_amn")

    with files["mmn"].open(encoding="utf-8") as stream:
        header = dimensions(stream)
        if len(header) != 3 or header[:2] != (bands, kpoints) or header[2] < 1:
            raise ValueError("wannier_mmn_dimensions_mismatch")
        neighbors = header[2]
        blocks = set()
        counts = [0] * kpoints
        for _ in range(kpoints * neighbors):
            block = tuple(map(int, next(stream, "").split()))
            if len(block) != 5 or any(not 1 <= k <= kpoints for k in block[:2]) or block in blocks:
                raise ValueError("invalid_or_incomplete_wannier_overlap_index")
            blocks.add(block)
            counts[block[0] - 1] += 1
            for _ in range(bands * bands):
                if not complex_pair(next(stream, "").split()):
                    raise ValueError("invalid_or_incomplete_wannier_overlap")
        if any(count != neighbors for count in counts) or any(line.strip() for line in stream):
            raise ValueError("wannier_mmn_neighbor_count_mismatch")
    return {
        "num_bands": bands,
        "num_kpoints": kpoints,
        "num_wann": num_wann,
        "neighbors": neighbors,
    }
