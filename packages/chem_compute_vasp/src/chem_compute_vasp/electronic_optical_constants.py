"""Optical constants from a Cartesian macroscopic dielectric response."""

import math

import numpy as np
from scipy.constants import c, electron_volt, epsilon_0, hbar
from scipy.integrate import trapezoid


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    scale = np.max(np.abs(vector)) if vector.shape == (3,) else 0
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("optical_surface_normal_invalid")
    vector = vector / scale
    return vector / np.linalg.norm(vector)


def _constants(energy, real, imag, polarization, model, height_m):
    xx, yy, zz, xy, yz, zx = (real + 1j * imag).T
    tensors = np.stack([xx, xy, zx, xy, yy, yz, zx, yz, zz], axis=-1).reshape(-1, 3, 3)
    fields = tensors @ polarization
    epsilon = fields @ polarization
    omega = energy * (electron_volt / hbar)
    if model == "sheet":
        sheet = -1j * epsilon_0 * omega * height_m * (epsilon - 1)
        return {
            "sheet_conductivity_real_s": sheet.real,
            "sheet_conductivity_imag_s": sheet.imag,
        }
    residual = np.max(np.abs(fields - epsilon[:, None] * polarization), axis=1)
    scale = np.max(np.abs(tensors), axis=(1, 2))
    valid = (residual <= 1e-8 * scale) & (epsilon.imag >= 0)
    index = np.sqrt(epsilon)
    return {
        "refractive_index": np.where(valid, index.real, np.nan),
        "extinction_coefficient": np.where(valid, index.imag, np.nan),
        "reflectance": np.where(valid, np.abs((1 - index) / (1 + index)) ** 2, np.nan),
        "absorption_cm_inverse": np.where(valid, 2 * omega * index.imag / (c * 100), np.nan),
    }


def optical_constants(energy, real, imag, direction, geometry, options, window):
    model = options["model"]
    normal = _unit(options["surface_normal"])
    if abs(float(normal @ direction)) > 1e-8:
        raise ValueError("optical_polarization_not_transverse_to_surface_normal")
    height_m = None
    if model == "sheet":
        axis = options.get("vacuum_axis_1based")
        cell = np.asarray(geometry.get("cell", []), dtype=float)
        if axis not in (1, 2, 3) or cell.shape != (3, 3) or not np.isfinite(cell).all():
            raise ValueError("sheet_optics_requires_xml_cell_and_vacuum_axis")
        plane = np.delete(cell, axis - 1, axis=0)
        cell_normal = np.cross(*plane)
        area = np.linalg.norm(cell_normal)
        if area == 0 or abs(float(normal @ (cell_normal / area))) < 1 - 1e-8:
            raise ValueError("sheet_optical_surface_normal_mismatch")
        height_m = abs(float(cell[axis - 1] @ (cell_normal / area))) * 1e-10
        if not math.isfinite(height_m) or height_m <= 0:
            raise ValueError("sheet_optical_cell_height_invalid")
    elif "vacuum_axis_1based" in options:
        raise ValueError("vacuum_axis_requires_sheet_optics")
    lo, hi = window
    if not np.isfinite([lo, hi]).all() or not lo < hi:
        raise ValueError("optical_window_invalid")
    selected = (energy >= lo) & (energy <= hi)
    if lo < energy[0] or hi > energy[-1]:
        raise ValueError("optical_window_empty")
    knots = np.r_[lo, energy[(energy > lo) & (energy < hi)], hi]
    if np.any(selected):
        sample_energy = energy[selected]
        sample_real = real[selected]
        sample_imag = imag[selected]
    else:
        sample_energy = knots
        sample_real = np.column_stack([np.interp(knots, energy, column) for column in real.T])
        sample_imag = np.column_stack([np.interp(knots, energy, column) for column in imag.T])
    data = _constants(sample_energy, sample_real, sample_imag, direction, model, height_m)
    # Interpolate the dielectric response before evaluating nonlinear constants.
    at_knots = _constants(
        knots, np.column_stack([np.interp(knots, energy, column) for column in real.T]),
        np.column_stack([np.interp(knots, energy, column) for column in imag.T]),
        direction, model, height_m,
    )
    quantity = "sheet_conductivity_real_s" if model == "sheet" else "absorption_cm_inverse"
    integral = float(trapezoid(at_knots[quantity], knots))
    return {
        "model": model,
        "normal_cartesian_unit": normal.tolist(),
        "window_ev": list(window),
        "energy_ev": [float(value) for value in sample_energy],
        "cell_height_angstrom": height_m * 1e10 if height_m else None,
        "unavailable_rows": int((~np.isfinite(data[quantity])).sum()),
        "integral": {"quantity": quantity, "value": integral if math.isfinite(integral) else None},
        "values": {key: [float(x) if np.isfinite(x) else None for x in column] for key, column in data.items()},
    }
