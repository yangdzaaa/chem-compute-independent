"""Gaussian projection of the shared Ester Studio IR broadening algorithm."""

from __future__ import annotations

from typing import Any

from chem_compute_core.molecular_spectroscopy import IR_PROFILE as IR_PROFILE
from chem_compute_core.molecular_spectroscopy import build_infrared_spectrum as _build

IR_SPECTRUM_SCHEMA = "chem.compute.gaussian.ir-spectrum.v1"


def build_infrared_spectrum(
    vibrations: dict[str, Any], *, source_sha256: str, segment_index: int
) -> dict[str, Any]:
    return _build(vibrations, source_sha256=source_sha256, segment_index=segment_index,
                  schema_version=IR_SPECTRUM_SCHEMA)
