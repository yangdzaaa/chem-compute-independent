"""Optical response, GW observations and Wannier interpolation inputs."""

import math
import re
from xml.etree import ElementTree as ET


class ResponseTarget:
    """Retain only ALGO and a single requested dielectric tensor, even in large projected runs."""

    def __init__(self, response, *, transitions=False):
        self.response = response
        self.transitions = transitions
        self.algorithm = None
        self.tensor = None
        self.builder = None
        self.depth = 0
        self.rows = 0

    def start(self, tag, attrs):
        if not self.depth:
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
            elif tag != "i" or attrs.get("name") != "ALGO":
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
        if self.depth:
            self.builder.end(tag)
            self.depth -= 1
            if not self.depth:
                node = self.builder.close()
                self.builder = None
                if tag == "i":
                    self.algorithm = node.text.strip()
                else:
                    self.tensor = node


def optics(path, item):
    import numpy as np
    from scipy.constants import c, electron_volt, hbar

    direction = np.asarray(item["polarization"], float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or not np.linalg.norm(direction):
        raise ValueError("nonzero_polarization_required")
    x, y, z = direction / np.linalg.norm(direction)
    weights = np.array([x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * z * x])
    target = ResponseTarget(item.get("response"))
    ET.parse(path, parser=ET.XMLParser(target=target))
    algorithm = target.algorithm
    node = target.tensor
    if node is None:
        raise ValueError("select_one_dielectric_response_by_comment")
    label = node.get("comment", "unnamed")
    pair = []
    for part in ("real", "imag"):
        rows = node.findall(part + "/array/set/r")
        if not 2 <= len(rows) <= 50000:
            raise ValueError("dielectric_grid_missing_or_large")
        table = np.asarray([r.text.split() for r in rows], float)
        if table.shape[1] != 7 or not np.isfinite(table).all():
            raise ValueError("six_component_symmetric_tensor_required")
        pair.append(table)
    real, imag = pair
    energy = real[:, 0]
    if energy[0] < 0 or not np.all(np.diff(energy) > 0) or not np.array_equal(energy, imag[:, 0]):
        raise ValueError("dielectric_grid_mismatch")
    epsilon = real[:, 1:] @ weights + 1j * (imag[:, 1:] @ weights)
    alpha = 2 * energy * electron_volt * np.sqrt(epsilon).imag / (hbar * c * 100)
    return {
        "algorithm": algorithm,
        "response": label,
        "unit_vector": [x, y, z],
        "photon_ev": energy.tolist(),
        "tensor_order": ["xx", "yy", "zz", "xy", "yz", "zx"],
        "real": real[:, 1:].tolist(),
        "imag": imag[:, 1:].tolist(),
        "epsilon_real": epsilon.real.tolist(),
        "epsilon_imag": epsilon.imag.tolist(),
        "absorption_cm_inverse": [
            float(a) if im >= 0 else None for a, im in zip(alpha, epsilon.imag, strict=True)
        ],
        "negative_loss_points": int((epsilon.imag < 0).sum()),
        "points": len(energy),
        "assumptions": "bulk nonmagnetic medium, scalar e^T epsilon e; physical absorption for a transverse principal polarization only",
    }


def bse(path, item):
    """Read explicitly method-bound discrete excitations as printed by VASP."""
    target = ResponseTarget(None, transitions=True)
    ET.parse(path, parser=ET.XMLParser(target=target))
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
    return {
        "algorithm": target.algorithm,
        "points": len(transitions),
        "transitions": transitions,
        "lowest_reported_transition_ev": min(v["energy_ev"] for v in transitions),
        "optical_gap_ev": None,
        "binding_energy_ev": None,
    }


def gw(path, item):
    points = []
    blocks = {}
    k = spin = None
    reading = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if match := re.search(r"spin component\s+(\d+)", line, re.I):
                spin = int(match[1])
                k = None
                reading = False
            if match := re.search(r"k-point\s+(\d+)\s*:", line, re.I):
                k = int(match[1])
                reading = False
            if "KS-energies" in line and "QP-energies" in line:
                if not k or line.index("KS-energies") > line.index("QP-energies"):
                    raise ValueError("unsupported_qp_header")
                if (spin, k) in blocks:
                    raise ValueError("repeated_qp_table_select_one_run")
                blocks[spin, k] = []
                reading = True
                continue
            fields = line.split()
            if not reading or not fields:
                continue
            if not fields[0].isdigit():
                reading = False
                continue
            band = int(fields[0])
            observed = blocks[spin, k]
            if band < 1 or (observed and band != observed[-1] + 1):
                raise ValueError("qp_band_order_mismatch")
            observed.append(band)
            ks, qp = (float(value.replace("D", "E").replace("d", "e")) for value in fields[1:3])
            if not math.isfinite(ks + qp) or len(points) >= 100000:
                raise ValueError("qp_table_invalid_or_large")
            points.append(
                {
                    "spin": spin,
                    "kpoint": k,
                    "band": band,
                    "ks_ev": ks,
                    "qp_ev": qp,
                    "correction_ev": qp - ks,
                }
            )
    if not points:
        raise ValueError("qp_table_missing")
    if len({tuple(bands) for bands in blocks.values()}) != 1 or any(
        not block for block in blocks.values()
    ):
        raise ValueError("incomplete_qp_blocks")
    return {
        "quasiparticles": points,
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
