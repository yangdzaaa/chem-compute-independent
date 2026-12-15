"""Optical response, GW observations and Wannier interpolation inputs."""

import math
import re
from xml.etree import ElementTree as ET


class ResponseTarget:
    """Retain only ALGO and a single requested dielectric tensor, even in large projected runs."""

    def __init__(self, response):
        self.response = response
        self.algorithm = None
        self.tensor = None
        self.builder = None
        self.depth = 0

    def start(self, tag, attrs):
        if not self.depth:
            if tag == "dielectricfunction" and self.response in (
                None,
                attrs.get("comment", "unnamed"),
            ):
                if self.tensor is not None:
                    raise ValueError("select_one_dielectric_response_by_comment")
            elif tag != "i" or attrs.get("name") != "ALGO":
                return
            self.builder = ET.TreeBuilder()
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


def gw(path, item):
    points = []
    k = spin = None
    reading = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if match := re.search(r"spin component\s+(\d+)", line, re.I):
                spin = int(match[1])
            if match := re.search(r"k-point\s+(\d+)\s*:", line, re.I):
                k = int(match[1])
                reading = False
            if "KS-energies" in line and "QP-energies" in line:
                if not k or line.index("KS-energies") > line.index("QP-energies"):
                    raise ValueError("unsupported_qp_header")
                reading = True
                continue
            fields = line.split()
            if not reading or not fields:
                continue
            if not fields[0].isdigit():
                reading = False
                continue
            ks, qp = map(float, fields[1:3])
            if not math.isfinite(ks + qp) or len(points) >= 100000:
                raise ValueError("qp_table_invalid_or_large")
            points.append(
                {
                    "spin": spin,
                    "kpoint": k,
                    "band": int(fields[0]),
                    "ks_ev": ks,
                    "qp_ev": qp,
                    "correction_ev": qp - ks,
                }
            )
    if not points:
        raise ValueError("qp_table_missing")
    return {
        "quasiparticles": points,
        "points": len(points),
        "reference": "OUTCAR as stored",
        "gap_ev": None,
        "coverage_verified": False,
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
            table[-1].append(float(value))
    if not table or len({len(r) for r in table}) != 1:
        raise ValueError("incomplete_wannier_eig")
    return {
        "eigenvalues_ev": table,
        "nbands": len(table[0]),
        "nkpoints": len(table),
        "reference": "as stored",
        "gap_ev": None,
    }
