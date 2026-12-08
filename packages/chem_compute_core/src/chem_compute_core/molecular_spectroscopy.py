"""Native IR projection adapted from Ester Studio 2.2.3 spectroscopy.ts.

Copyright (c) 2026 Zixuan Zhang. This is an unofficial Chem Compute adaptation
of buildInfraredSpectrum and lorentzianPeak. See ester_studio_LICENSE.txt.
Upstream: https://github.com/Ahey1/Ester-Studio/releases/tag/v2.2.3
Engine readers supply paired quantities; this module only processes the data.
"""

from __future__ import annotations

import math
from typing import Any

IR_SPECTRUM_SCHEMA = "chem.compute.molecular.ir-spectrum.v1"
IR_PROFILE = {
    "version": "ester-studio.ir-lorentzian.v1",
    "upstream_version": "2.2.3",
    "implementation": "Chem Compute unofficial adaptation",
    "peak_shape": "lorentzian",
    "fwhm_cm1": 16.0,
    "frequency_scale_factor": 1.0,
    "normalized": False,
    "samples": 1001,
    "range_padding_fwhm": 5.0,
}


def build_infrared_spectrum(
    vibrations: dict[str, Any], *, source_sha256: str, segment_index: int,
    schema_version: str = IR_SPECTRUM_SCHEMA,
) -> dict[str, Any]:
    """Keep source-order modes, zero intensity and missing intensities distinct.

    Unit-area broadening preserves each printed integrated intensity. Frequencies
    remain unscaled, including imaginary modes; rigid modes are not inferred
    from a frequency threshold. cclib supplies Gaussian IR intensities in km/mol.
    """
    result: dict[str, Any] = {
        "schema_version": schema_version,
        "source_sha256": source_sha256,
        "segment_index": segment_index,
        "profile": dict(IR_PROFILE),
        "x_axis_unit": "cm⁻¹",
        "y_axis_unit": "(km/mol)/(cm⁻¹)",
        "stick_intensity_unit": "km/mol",
        "status": "unavailable",
        "sticks": [],
        "points": [],
    }
    frequencies, intensities = vibrations.get("vibfreqs"), vibrations.get("vibirs")
    if not isinstance(frequencies, list) or not isinstance(intensities, list):
        result["reason"] = "frequency_or_ir_intensity_unavailable"
        return result
    if len(frequencies) != len(intensities):
        result["reason"] = "frequency_intensity_count_mismatch"
        return result
    sticks = [
        {"mode_index": index, "x": float(frequency), "y": float(intensity)}
        for index, (frequency, intensity) in enumerate(
            zip(frequencies, intensities, strict=True), 1
        )
        if isinstance(frequency, (int, float))
        and isinstance(intensity, (int, float))
        and math.isfinite(frequency)
        and math.isfinite(intensity)
        and intensity >= 0
    ]
    result["omitted_mode_count"] = len(frequencies) - len(sticks)
    if not sticks:
        result["reason"] = "no_available_ir_modes"
        return result
    fwhm = IR_PROFILE["fwhm_cm1"]
    padding = IR_PROFILE["range_padding_fwhm"] * fwhm
    lower = min(stick["x"] for stick in sticks) - padding
    upper = max(stick["x"] for stick in sticks) + padding
    points = []
    for index in range(IR_PROFILE["samples"]):
        x = lower + (upper - lower) * index / (IR_PROFILE["samples"] - 1)
        y = math.fsum(
            stick["y"] * (2 / (math.pi * fwhm)) / (1 + (2 * (x - stick["x"]) / fwhm) ** 2)
            for stick in sticks
        )
        points.append({"x": x, "y": y})
    return {
        **result,
        "status": "available",
        "sticks": sticks,
        "points": points,
        "range_cm1": [lower, upper],
    }
