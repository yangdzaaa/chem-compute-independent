"""Explicit atom-group MSD choices for the GROMACS selection-based tool."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chem_compute_md.rdf_profile import GromacsRdfParameters


class GromacsMsdParameters(BaseModel):
    """Three-dimensional atom MSD, without automatic diffusion qualification."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    profile_id: ClassVar[str] = "gromacs.msd.atom-3d.v1"

    analysis_selection: str = Field(min_length=1, max_length=120)
    analysis_start_ps: float = Field(ge=0, allow_inf_nan=False)
    analysis_end_ps: float = Field(gt=0, allow_inf_nan=False)
    msd_restart_ps: float = Field(gt=0, allow_inf_nan=False)
    msd_max_lag_ps: float = Field(gt=0, allow_inf_nan=False)
    msd_fit_start_ps: float = Field(ge=0, allow_inf_nan=False)
    msd_fit_end_ps: float = Field(gt=0, allow_inf_nan=False)

    @field_validator("analysis_selection")
    @classmethod
    def static_atom_group(cls, value: str) -> str:
        return GromacsRdfParameters.atom_group(value)

    @model_validator(mode="after")
    def validate_windows(self) -> GromacsMsdParameters:
        # gromacs_commands emits decimal strings. Compare their actual span
        # without losing a boundary to binary subtraction (e.g. 0.3 - 0.1).
        duration = Decimal(str(self.analysis_end_ps)) - Decimal(str(self.analysis_start_ps))
        if duration <= 0:
            raise ValueError("msd_analysis_window_must_increase")
        if Decimal(str(max(self.msd_restart_ps, self.msd_max_lag_ps))) > duration:
            raise ValueError("msd_restart_and_max_lag_must_fit_analysis_window")
        if not self.msd_fit_start_ps < self.msd_fit_end_ps <= self.msd_max_lag_ps:
            raise ValueError("msd_fit_window_must_increase_within_max_lag")
        return self

    def observation(self) -> dict[str, Any]:
        return {
            **self.model_dump(),
            "profile_id": self.profile_id,
            "position_type": "atom",
            "dimensions": 3,
            "periodic": True,
            "make_molecules_whole": True,
            "time_unit": "ps",
            "msd_unit": "nm^2",
            "fit_time_origin": "lag_from_reference",
            "qualification": "observable_not_statistical_acceptance",
        }


def supported_gromacs_msd_version(value: str) -> bool:
    """Older msd rounds times and can silently corrupt lag bins; require a stable 2025+ release."""
    match = re.fullmatch(r"(20[0-9]{2})(?:\.[0-9]+)+(?:-conda_forge)?", value)
    return match is not None and int(match[1]) >= 2025


class GromacsMsdSource(GromacsMsdParameters):
    """Analysis provenance; the input file need not be the uncut parent trajectory."""

    trajectory_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    tpr_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    index_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    gromacs_version: str

    @field_validator("gromacs_version")
    @classmethod
    def stable_version(cls, version: str) -> str:
        if not supported_gromacs_msd_version(version):
            raise ValueError("expected stable GROMACS 2025+")
        return version

    def fit_inputs(self, name: str, digest: str) -> dict[str, Any]:
        return dict(
            dimensions=3,
            time_unit="ps",
            msd_unit="nm^2",
            fit_start=self.msd_fit_start_ps,
            fit_end=self.msd_fit_end_ps,
            xvg_files=[
                dict(
                    path=name,
                    expected_sha256=digest,
                    gromacs_source=self.model_dump(exclude_none=True),
                )
            ],
        )
