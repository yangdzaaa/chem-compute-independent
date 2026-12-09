"""Composition root for molecular readers and existing scalar-field adapters."""
from __future__ import annotations

from importlib.metadata import version

from chem_compute_gaussian.scientific_reader import VERSION as GAUSSIAN_VERSION
from chem_compute_gaussian.scientific_reader import read_scientific as gaussian_reader
from chem_compute_orca.scientific_reader import VERSION as ORCA_VERSION
from chem_compute_orca.scientific_reader import read_scientific as orca_reader


def build_analysis_readers():
    library = "+cclib." + version("cclib")
    return {"gaussian": (GAUSSIAN_VERSION + library, gaussian_reader), "orca": (ORCA_VERSION + library, orca_reader)}
