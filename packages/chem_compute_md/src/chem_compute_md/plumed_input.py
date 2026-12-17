"""Render one-dimensional PLUMED input from explicit sampling parameters."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Literal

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


class SurfaceAxis(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    name: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,20}$")
    cv: Literal["distance", "torsion"]
    atoms: list[int] = Field(min_length=2, max_length=4)
    edges: list[float] = Field(min_length=2, max_length=257)

    @model_validator(mode="after")
    def check_axis(self):
        expected = 2 if self.cv == "distance" else 4
        if len(set(self.atoms)) != expected or len(self.atoms) != expected or min(self.atoms) < 0:
            raise ValueError(f"{self.cv} requires {expected} distinct zero-based atom indices")
        if self.name in {"metad", "rest", "time"} or any(
            a >= b for a, b in zip(self.edges, self.edges[1:], strict=False)
        ):
            raise ValueError("unsupported CV name or non-increasing surface edges")
        if self.cv == "torsion" and (self.edges[0], self.edges[-1]) != (-math.pi, math.pi):
            raise ValueError("torsion grid must cover -pi to pi in radians")
        if self.cv == "distance" and self.edges[0] < 0:
            raise ValueError("distance grid cannot have a negative lower edge")
        return self


class SurfaceWindow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    center: list[float] = Field(min_length=2, max_length=2)
    k: list[float] = Field(min_length=2, max_length=2)


class SurfaceMetadynamics(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    sigma: list[float] = Field(min_length=2, max_length=2)
    height_kj_mol: float = Field(gt=0)
    pace_steps: int = Field(gt=0)
    bias_factor: float = Field(gt=1)
    grid_bins: list[int] = Field(min_length=2, max_length=2)


class SurfaceRestart(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    protocol_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hills_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    hills_text: str = Field(min_length=1, max_length=1048576)
    checkpoint_step: int = Field(gt=0)
    bias_start_step: int = Field(ge=0)
    dt_ps: float = Field(gt=0)
    origin_ps: float = 0


class PlumedSurfaceProtocol(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    axes: list[SurfaceAxis] = Field(min_length=2, max_length=2)
    temperature_k: float = Field(gt=0)
    print_stride: int = Field(gt=0)
    windows: list[SurfaceWindow] | None = Field(default=None, min_length=2, max_length=32)
    metadynamics: SurfaceMetadynamics | None = None
    restart: SurfaceRestart | None = None

    @model_validator(mode="after")
    def check_protocol(self):
        if len({axis.name for axis in self.axes}) != 2 or (self.windows is None) == (
            self.metadynamics is None
        ):
            raise ValueError("two distinct axes require one bias method")
        if math.prod(len(axis.edges) - 1 for axis in self.axes) > 4096:
            raise ValueError("analysis surface grid exceeds 4096 cells")
        if self.windows is not None:
            if self.restart is not None:
                raise ValueError("bias history restart requires metadynamics")
            if len({tuple(window.center) for window in self.windows}) != len(self.windows):
                raise ValueError("duplicate surface window center")
            for window in self.windows:
                for axis, center, k in zip(self.axes, window.center, window.k, strict=True):
                    if not axis.edges[0] <= center < axis.edges[-1] or k <= 0:
                        raise ValueError("require window centers inside the grid and positive k")
        elif (
            min(self.metadynamics.sigma) <= 0
            or min(self.metadynamics.grid_bins) < 4
            or math.prod(self.metadynamics.grid_bins) > 1_000_000
        ):
            raise ValueError(
                "METAD grid requires positive widths, at least four bins per axis and up to one million grid cells"
            )
        return self


def _check_hills(protocol, digest):
    restart = protocol.restart
    history = hashlib.sha256(restart.hills_text.encode()).hexdigest()
    if restart.protocol_sha256 != digest or restart.hills_sha256 != history:
        raise ValueError("PLUMED restart requires the same protocol and the verified HILLS hash")
    names = [axis.name for axis in protocol.axes]
    fields = ["time", *names, *(f"sigma_{name}" for name in names), "height", "biasf"]
    meta = protocol.metadynamics
    pace = meta.pace_steps * restart.dt_ps
    dt = restart.dt_ps
    origin = restart.origin_ps
    if restart.bias_start_step >= restart.checkpoint_step or not math.isfinite(
        restart.checkpoint_step * dt + origin
    ):
        raise ValueError("invalid PLUMED bias time range")
    first_possible = (
        (restart.bias_start_step + meta.pace_steps - 1) // meta.pace_steps * meta.pace_steps
    )
    previous_step = None
    hills = 0
    header = False
    for line in restart.hills_text.splitlines():
        words = line.split()
        if words[:2] == ["#!", "FIELDS"]:
            if words[2:] != fields:
                raise ValueError("HILLS columns do not match supported fixed-width two-CV METAD")
            header = True
        elif words and not words[0].startswith("#"):
            if not header or len(words) != len(fields):
                raise ValueError("incomplete HILLS record")
            time, _, _, sigma1, sigma2, height, biasf = map(float, words)
            if (
                not all(math.isfinite(value) for value in map(float, words))
                or height < 0
                or not math.isclose(sigma1, meta.sigma[0], rel_tol=1e-6)
                or not math.isclose(sigma2, meta.sigma[1], rel_tol=1e-6)
                or not math.isclose(biasf, meta.bias_factor, rel_tol=1e-6)
            ):
                raise ValueError("HILLS widths or bias factor do not match the restart protocol")
            raw_step = (time - origin) / dt
            if not math.isfinite(raw_step):
                raise ValueError("invalid HILLS time on the declared step clock")
            step = round(raw_step)
            if (
                abs(time - (step * dt + origin)) > min(dt / 10, pace * 1e-5)
                or step % meta.pace_steps
                or (previous_step is not None and step - previous_step != meta.pace_steps)
                or (
                    previous_step is None
                    and not first_possible <= step <= first_possible + meta.pace_steps
                )
            ):
                raise ValueError("HILLS time reset, gap or invalid deposition cadence")
            previous_step = step
            hills += 1
    if previous_step != restart.checkpoint_step - restart.checkpoint_step % meta.pace_steps:
        raise ValueError("HILLS final deposition does not match the declared checkpoint step")
    return dict(
        hills_sha256=history,
        checked_hills=hills,
        last_deposition_step=previous_step,
        checkpoint_step=restart.checkpoint_step,
        bias_start_step=restart.bias_start_step,
        dt_ps=dt,
        origin_ps=origin,
    )


def render_plumed_surface(protocol):
    def csv(values):
        return ",".join(map(str, values))

    digest = hashlib.sha256(
        json.dumps(protocol.model_dump(exclude={"restart"}), sort_keys=True).encode()
    ).hexdigest()
    restart = _check_hills(protocol, digest) if protocol.restart is not None else None
    common = "RESTART\n" if restart else ""
    common += "UNITS LENGTH=nm TIME=ps ENERGY=kJ/mol\n"
    axes = []
    for axis in protocol.axes:
        common += f"{axis.name}: {axis.cv.upper()} ATOMS={csv(atom + 1 for atom in axis.atoms)}\n"
        definition = dict(
            name=axis.name, edges=axis.edges, unit="nm" if axis.cv == "distance" else "rad"
        )
        if axis.cv == "torsion":
            definition["period"] = 2 * math.pi
        axes.append(definition)
    args = csv(axis.name for axis in protocol.axes)
    printing = f"STRIDE={protocol.print_stride} FILE=COLVAR"
    surface = dict(axes=axes)
    result = dict(
        protocol_sha256=digest,
        analysis_inputs=dict(temperature_k=protocol.temperature_k, surface=surface),
    )
    if protocol.windows is not None:
        result["windows"] = [
            dict(
                window=i,
                plumed_dat=common + f"rest: RESTRAINT ARG={args} AT={csv(w.center)} "
                f"KAPPA={csv(w.k)}\nPRINT ARG={args},rest.bias {printing}\n",
            )
            for i, w in enumerate(protocol.windows)
        ]
        surface["windows"] = [
            dict(center=w.center, k=w.k, colvar=dict(path=f"window-{i:03}/COLVAR", time_unit="ps"))
            for i, w in enumerate(protocol.windows)
        ]
        return result
    meta = protocol.metadynamics
    result["plumed_dat"] = (
        common + f"metad: METAD ARG={args} SIGMA={csv(meta.sigma)} HEIGHT={meta.height_kj_mol} "
        f"PACE={meta.pace_steps} BIASFACTOR={meta.bias_factor} TEMP={protocol.temperature_k} "
        f"GRID_MIN={csv(a.edges[0] for a in protocol.axes)} GRID_MAX={csv(a.edges[-1] for a in protocol.axes)} "
        f"GRID_BIN={csv(meta.grid_bins)} FILE=HILLS CALC_RCT\nPRINT ARG={args},metad.rbias {printing}\n"
    )
    surface["reweight"] = dict(
        colvar=dict(path="COLVAR", time_unit="ps", energy_unit="kJ/mol", bias="metad.rbias")
    )
    if restart:
        result["bias_restart"] = restart
    return result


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
