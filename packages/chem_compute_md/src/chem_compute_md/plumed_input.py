"""Render one-dimensional PLUMED input from explicit sampling parameters."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RestraintWindow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    center: float
    k: float = Field(gt=0)


class Metadynamics(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    sigma: float = Field(gt=0)
    height_kj_mol: float = Field(gt=0)
    pace_steps: int = Field(gt=0)
    bias_factor: float = Field(gt=1)
    grid_bins: int = Field(ge=4, le=10000)


class PlumedProtocol(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    atoms: list[int] = Field(min_length=2, max_length=4)
    cv: str
    edges: list[float] = Field(min_length=2, max_length=10001)
    temperature_k: float = Field(gt=0)
    print_stride: int = Field(gt=0)
    windows: list[RestraintWindow] | None = Field(default=None, min_length=2, max_length=64)
    metadynamics: Metadynamics | None = None

    @model_validator(mode="after")
    def check_protocol(self):
        if (self.windows is None) == (self.metadynamics is None):
            raise ValueError("provide restraint windows or well-tempered metadynamics")
        required_atoms = {"distance": 2, "torsion": 4}.get(self.cv)
        if (
            len(self.atoms) != required_atoms
            or min(self.atoms) < 0
            or len(set(self.atoms)) != len(self.atoms)
        ):
            raise ValueError("distance needs two and torsion four distinct zero-based atom indices")
        if any(b <= a for a, b in zip(self.edges, self.edges[1:], strict=False)):
            raise ValueError("free energy grid must increase")
        if self.cv == "torsion" and (self.edges[0], self.edges[-1]) != (-math.pi, math.pi):
            raise ValueError("torsion grid must cover exactly -pi to pi in radians")
        if self.cv == "distance" and self.edges[0] < 0:
            raise ValueError("distance grid requires a nonnegative lower edge")
        if self.windows and (
            not self.edges[0] <= self.windows[0].center < self.windows[-1].center < self.edges[-1]
            or any(
                b.center <= a.center for a, b in zip(self.windows, self.windows[1:], strict=False)
            )
        ):
            raise ValueError("window centers must increase inside the free energy grid")
        return self


def render_plumed(protocol):
    cv = protocol.cv
    unit = "nm" if cv == "distance" else "rad"
    atoms = ",".join(str(atom + 1) for atom in protocol.atoms)
    common = f"UNITS LENGTH=nm TIME=ps ENERGY=kJ/mol\ncv: {cv.upper()} ATOMS={atoms}\n"
    analysis = {"edges": protocol.edges, "temperature_k": protocol.temperature_k, "cv_unit": unit}
    if cv == "torsion":
        analysis["period"] = 2 * math.pi
    print_out = f"STRIDE={protocol.print_stride} FILE=COLVAR"
    if protocol.windows:
        windows = []
        for index, window in enumerate(protocol.windows):
            text = (
                common
                + f"rest: RESTRAINT ARG=cv AT={window.center} KAPPA={window.k}\nPRINT ARG=cv,rest.bias {print_out}\n"
            )
            windows.append(
                {"window": index, "center": window.center, "k": window.k, "plumed_dat": text}
            )
        analysis["colvar_windows"] = [
            {
                "path": f"window-{row['window']:03}/COLVAR",
                "cv": "cv",
                "time_unit": "ps",
                "center": row["center"],
                "k": row["k"],
            }
            for row in windows
        ]
        return {"windows": windows, "analysis_inputs": analysis}
    meta = protocol.metadynamics
    lo, hi = protocol.edges[0], protocol.edges[-1]
    bias = (
        f"METAD ARG=cv SIGMA={meta.sigma} HEIGHT={meta.height_kj_mol} PACE={meta.pace_steps} "
        f"BIASFACTOR={meta.bias_factor} TEMP={protocol.temperature_k} "
        f"GRID_MIN={lo} GRID_MAX={hi} GRID_BIN={meta.grid_bins} FILE=HILLS CALC_RCT"
    )
    analysis["colvar"] = {
        "path": "COLVAR",
        "cv": "cv",
        "cv_unit": unit,
        "time_unit": "ps",
        "energy_unit": "kJ/mol",
        "bias": "metad.rbias",
    }
    return {
        "plumed_dat": common + f"metad: {bias}\nPRINT ARG=cv,metad.rbias {print_out}\n",
        "analysis_inputs": analysis,
    }
