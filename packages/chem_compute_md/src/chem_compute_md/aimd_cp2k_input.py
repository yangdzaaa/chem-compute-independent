"""Read literal CP2K input metadata without invoking the CP2K preprocessor."""

import shlex
from collections.abc import Callable
from typing import Any

from .aimd_models import TrajectorySourceError
from .aimd_trajectory_logs import quickstep_initial_positions

_TIMESTEP_FACTORS = {"fs": 1.0, "ps": 1000.0}
_MODE = {
    "MD": "md",
    "ENERGY": "single_point",
    "ENERGY_FORCE": "single_point",
    "GEO_OPT": "ionic_steps",
    "CELL_OPT": "ionic_steps",
}


class StaticGeometry:
    """Transient literal SUBSYS cards, never stored in the trajectory metadata."""

    def __init__(self) -> None:
        self.cell: dict[str, list[str]] = {}
        self.coords: list[list[str]] = []
        self.seen: set[str] = set()
        self.unsupported = False
        self.kind: str | None = None
        self.fixed: list[dict[str, list[str]]] = []
        self.unsupported_constraint = False
        self.anchor = None

    def section(self, name: str, args: list[str]) -> None:
        if name == "KIND":
            self.kind = args[0] if len(args) == 1 else None
        if name in {"EXT_RESTART", "TOPOLOGY", "CELL_REF"}:
            self.unsupported = True
        if name in {"FORCE_EVAL", "SUBSYS", "CELL", "COORD"}:
            self.unsupported |= name in self.seen
            self.seen.add(name)

    def record(self, sections: list[str], tokens: list[str]) -> None:
        if sections == ["FORCE_EVAL", "SUBSYS", "CELL"]:
            key = tokens[0].upper()
            self.unsupported |= key in self.cell or key not in {"A", "B", "C", "PERIODIC"}
            self.cell[key] = tokens[1:]
        elif sections == ["FORCE_EVAL", "SUBSYS", "COORD"]:
            self.coords.append(tokens)
        elif sections == ["FORCE_EVAL", "SUBSYS", "KIND"] and tokens[0].upper() == "ELEMENT":
            self.unsupported |= tokens[1:] != [self.kind]

    def fixed_review(self, segment, frame, prior, *, unpaired_tail=False):
        """Check literal CP2K constraints against the ordered initial XYZ and saved positions."""
        import numpy as np
        from ase.geometry import find_mic

        def unavailable(reason):
            return dict(status="unverified", reason=reason)

        if prior is not None and prior["status"] != "input_geometry_matched":
            return prior
        if prior is None:
            if frame.native_step not in (0, 1) or frame.calculation_mode != "ionic_steps":
                return unavailable("initial_geo_opt_evaluation_required")
            if self.unsupported_constraint:
                return unavailable("unsupported_constraint_declaration")
            positions = frame.positions
            if frame.native_step == 1:
                # The printed startup geometry is not a trajectory frame. It can
                # anchor a mask but cannot fill a restart overlap or supply SCF.
                if segment.allow_partial_tail or not segment.log_path:
                    return unavailable("initial_geo_opt_evaluation_required")
                startup = quickstep_initial_positions(segment.log_path, frame.symbols)
                if startup is None:
                    return unavailable("initial_geo_opt_evaluation_required")
                positions = np.asarray(startup)
            checked = self.review(segment, frame, purpose="GEO_OPT", reference_positions=positions)
            if checked["status"] != "matched":
                return unavailable(checked["reason"])
            sites = {}
            for block in self.fixed:
                axes = block.get("COMPONENTS_TO_FIX", [])
                if (len(axes) != 1 or axes[0].upper() not in {"X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"}
                        or not block.get("LIST")):
                    return unavailable("explicit_list_and_components_required")
                components = axes[0].upper()
                if components != "XYZ" and (
                    not np.array_equal(frame.cell, np.diag(np.diag(frame.cell)))
                    or np.any(np.diag(frame.cell) <= 0)
                ):
                    return unavailable("partial_axes_require_positive_diagonal_cell")
                for token in block["LIST"]:
                    bounds = token.split("..")
                    if len(bounds) > 2 or any(
                        not (n.isascii() and n.isdecimal() and len(n) <= 10) for n in bounds
                    ):
                        return unavailable("literal_atom_numbers_required")
                    first, last = int(bounds[0]), int(bounds[-1])
                    if not 1 <= first <= last <= len(frame.symbols):
                        return unavailable("invalid_fixed_atom_range")
                    for index in range(first - 1, last):
                        if index in sites:
                            return unavailable("duplicate_or_out_of_range_fixed_atom")
                        sites[index] = components
            self.anchor = frame.symbols, frame.cell, positions
            prior = dict(
                status="input_geometry_matched", atom_index_base=0,
                sites=[dict(atom_1based=i+1, atom_index=i, symbol=frame.symbols[i],
                            components_to_fix=axes) for i, axes in sorted(sites.items())],
                active_mask=[[axis not in sites.get(i, "") for axis in "XYZ"]
                             for i in range(len(frame.symbols))],
                mask_basis="direct",
                scope="CP2K FIXED_ATOMS input in XYZ file order; true means mobile. Initial "
                      "geometry and saved fixed components checked, not proof of execution, "
                      "force projection or convergence.",
            )
            if frame.native_step == 0:
                return dict(prior, initial_native_step=0)
            prior.update(
                anchor_source="quickstep_startup_coordinates_angstrom",
                first_saved_native_step=1,
                startup_input_maximum_displacement_angstrom=checked["maximum_displacement_angstrom"],
            )
        if frame.calculation_mode != "ionic_steps" and not unpaired_tail:
            return unavailable("unpaired_geo_opt_evaluation")
        symbols, cell, positions = self.anchor
        if frame.symbols != symbols or not np.allclose(frame.cell, cell, atol=2e-6, rtol=0):
            return unavailable("ordered_atoms_or_cell_changed")
        delta = find_mic(frame.positions - positions, frame.cell, segment.pbc)[0]
        if np.any(np.abs(delta[~np.asarray(prior["active_mask"])]) > 3e-5):
            return unavailable("fixed_components_changed")
        if unpaired_tail:
            prior.update(
                unpaired_tail_native_step=frame.native_step,
                tail_scope="Checked fixed coordinates only; no pairing to a numbered evaluation or SCF.",
            )
        return prior

    def review(self, segment: Any, frame: Any, *, purpose="single-point", reference_positions=None) -> dict[str, Any]:
        import numpy as np
        from ase import units
        from ase.data import atomic_numbers
        from ase.geometry import find_mic

        def vector(fields: list[str]) -> list[float]:
            scale = 1.0
            if len(fields) == 4:
                scale = {"[angstrom]": 1.0, "[bohr]": units.Bohr}[fields[0].lower()]
                fields = fields[1:]
            if len(fields) != 3:
                raise ValueError
            return [float(x.upper().replace("D", "E")) * scale for x in fields]

        def conflict(reason: str) -> None:
            raise TrajectorySourceError(
                "cp2k_input_geometry_conflict", f"CP2K {purpose} input conflicts with XYZ segment: {reason}",
                path=segment.input_path, step=frame.native_step,
            )

        if self.unsupported:
            return dict(status="unverified", reason="nonliteral_or_indirect_geometry")
        try:
            cell = np.asarray([vector(self.cell[key]) for key in "ABC"])
            if not np.isfinite(cell).all() or np.linalg.det(cell) <= 0:
                raise ValueError
        except (KeyError, ValueError):
            return dict(status="unverified", reason="explicit_cell_vectors_required")
        if not np.allclose(cell, frame.cell, atol=2e-6, rtol=0):
            conflict("cell vectors")
        periodic = " ".join(self.cell.get("PERIODIC", [])).upper()
        if periodic in {"X", "Y", "Z", "XY", "XZ", "YZ", "XYZ", "NONE"}:
            if tuple(axis in periodic for axis in "XYZ") != tuple(segment.pbc):
                conflict("periodicity")
        else:
            return dict(status="partial", checked=["cell"], reason="explicit_periodicity_required")
        # Custom KIND labels, scaled positions or external coordinates must not
        # be interpreted as the generator's ordered elemental Cartesian rows.
        partial = dict(status="partial", checked=["cell", "periodicity"], reason="literal_cartesian_sites_required")
        if not self.coords or any(row[0] not in atomic_numbers or len(row) != 4 for row in self.coords):
            return partial
        try:
            positions = np.asarray([vector(row[1:]) for row in self.coords])
        except ValueError:
            return partial
        if not np.isfinite(positions).all():
            return partial
        if tuple(row[0] for row in self.coords) != frame.symbols:
            conflict("atom order or count")
        minimum_image: Callable[[np.ndarray, np.ndarray, tuple[bool, bool, bool]], tuple[np.ndarray, np.ndarray]] = find_mic
        reference = frame.positions if reference_positions is None else reference_positions
        _, distances = minimum_image(positions - reference, cell, segment.pbc)
        if np.any(distances > 3e-5):
            conflict("positions")
        return dict(status="matched", checked=["cell", "periodicity", "ordered_positions"],
                    maximum_displacement_angstrom=float(max(distances)))


def input_evidence(path, *, geometry=None):
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("CP2K input exceeds the metadata inspection budget")
    values, sections, dependencies = {}, [], {}
    constraints, bias = set(), set()
    thermostat = None
    parameters = {}
    for line in raw.decode("utf-8").splitlines():
        if line.lstrip().startswith("@"):
            return dict(
                status="unresolved_preprocessor_directives",
                applicability="caller_can_supply_a_resolved_input_copy",
            )
        lexer = shlex.shlex(line, posix=True)
        lexer.commenters = "#!"
        lexer.whitespace_split = True
        tokens = list(lexer)
        if not tokens:
            continue
        tag, *args = tokens
        name = tag.upper()
        if name == "&END":
            if not sections or (args and args[0].upper() != sections[-1]):
                raise ValueError("CP2K input has an unmatched section ending")
            sections.pop()
        elif name.startswith("&"):
            sections.append(name[1:])
            if geometry is not None:
                geometry.section(name[1:], args)
                if sections[:2] == ["MOTION", "CONSTRAINT"]:
                    if sections[2:] == ["FIXED_ATOMS"]:
                        geometry.fixed.append({})
                    elif len(sections) > 2:
                        geometry.unsupported_constraint = True
                    geometry.unsupported_constraint |= bool(args)
            if sections == ["MOTION", "MD", "THERMOSTAT"]:
                if thermostat is not None:
                    raise ValueError("ambiguous CP2K input with multiple MD THERMOSTAT sections")
                thermostat = {}
            if sections[:2] == ["MOTION", "CONSTRAINT"]:
                constraints.add("/".join(sections[2:]) or "CONSTRAINT")
            if sections[:3] == ["MOTION", "FREE_ENERGY", "METADYN"] or (
                sections[:2] == ["MOTION", "CONSTRAINT"] and sections[-1] == "RESTRAINT"
            ):
                bias.add("/".join(sections[1:]))
        elif geometry is not None and sections[:2] == ["MOTION", "CONSTRAINT"]:
            if (sections[2:] != ["FIXED_ATOMS"] or name not in {"LIST", "COMPONENTS_TO_FIX"}
                    or not args or name in geometry.fixed[-1]):
                geometry.unsupported_constraint = True
            else:
                geometry.fixed[-1][name] = args
        elif geometry is not None and sections[:2] == ["FORCE_EVAL", "SUBSYS"]:
            geometry.record(sections, tokens)
        elif sections == ["MOTION", "FREE_ENERGY", "METADYN"] and name == "USE_PLUMED":
            _set(values, name, args)
        elif sections[:3] == ["MOTION", "MD", "THERMOSTAT"]:
            if len(sections) == 3 and name == "TYPE":
                _set(thermostat, name, args)
            elif len(sections) == 4 and name == "TIMECON":
                _set(parameters.setdefault(sections[-1], {}), name, args)
        elif sections == ["GLOBAL"] and name in {"RUN_TYPE", "PROJECT", "PROJECT_NAME"}:
            _set(values, "RUN_TYPE" if name == "RUN_TYPE" else "PROJECT", args)
        elif sections == ["MOTION", "MD"] and name in {"TIMESTEP", "ENSEMBLE"}:
            _set(values, name, args)
        elif sections == ["FORCE_EVAL", "DFT"] and name in {
            "BASIS_SET_FILE_NAME", "POTENTIAL_FILE_NAME",
        }:
            if len(args) != 1:
                raise ValueError(f"invalid CP2K input {name}")
            dependencies[args[0]] = name.lower()
        elif sections == ["EXT_RESTART"] and name == "RESTART_FILE_NAME":
            _set(values, name, args)
            dependencies[args[0]] = "restart_file_name"
    if sections:
        raise ValueError("CP2K input has an unterminated section")
    if thermostat is not None:
        # CP2K 7.1 MOTION/MD/THERMOSTAT/TYPE defaults to NOSE even if
        # another parameter subsection (e.g. &CSVR) is present.
        kind = _first(thermostat, "TYPE")
        selected = kind or "NOSE"
        thermostat = dict(
            kind=selected,
            kind_source="explicit" if kind else "cp2k_default",
            inactive_parameter_sections=sorted(parameters.keys() - {selected}),
            **parameters.get(selected, {}),
        )
    timestep = values.get("TIMESTEP")
    dt = None
    if timestep:
        unit = timestep[0].strip("[]").casefold() if len(timestep) == 2 else "fs"
        dt = float(timestep[-1].replace("D", "E").replace("d", "e")) * _TIMESTEP_FACTORS.get(
            unit, 0
        )
        if not 0 < dt < float("inf"):
            raise ValueError("CP2K input TIMESTEP requires a positive finite value in fs or ps")
    return dict(
        status="literal_keywords",
        run_type=_first(values, "RUN_TYPE"),
        ensemble=_first(values, "ENSEMBLE"),
        project_name=(values.get("PROJECT") or [None])[0],
        timestep_fs=dt,
        sampling_declarations=dict(
            constraint_sections=sorted(constraints),
            bias_sections=sorted(bias),
            use_plumed=_first(values, "USE_PLUMED"),
            **({"thermostat": thermostat} if thermostat else {}),
        ),
        declared_dependencies=dependencies,
        output_identity="checked_only_against_available_native_time_and_run_type",
    )


def _set(values, name, args):
    if not args or len(args) > (2 if name in {"TIMESTEP", "TIMECON"} else 1):
        raise ValueError(f"invalid CP2K input {name}")
    prior = values.setdefault(name, args)
    if prior != args:
        raise ValueError(f"conflicting CP2K input {name}")


def _first(values, name):
    return values[name][0].upper() if name in values else None


def thermostat_matches(kind, reported):
    """Return None when the native thermostat naming convention is unsupported."""
    aliases = {
        "CSVR": {"csvr", "canonical sampling/velocity rescaling"},
        "NOSE": {"nose-hoover", "nose-hoover-chains"},
    }
    if kind not in aliases or not reported:
        return None
    return reported.casefold().replace("_", "-") in aliases[kind]


def crosscheck_input(segment, evidence, frame, geometry, *, unpaired_tail=False):
    if evidence["status"] != "literal_keywords":
        return
    expected_mode = _MODE.get(evidence["run_type"])
    if expected_mode and frame.calculation_mode not in {"unknown", expected_mode}:
        raise TrajectorySourceError(
            "cp2k_input_mode_conflict",
            "CP2K input RUN_TYPE disagrees with native output",
            path=segment.input_path,
            step=frame.native_step,
        )
    if evidence["run_type"] == "GEO_OPT" and geometry.fixed:
        evidence["fixed_atoms_review"] = geometry.fixed_review(
            segment, frame, evidence.get("fixed_atoms_review"), unpaired_tail=unpaired_tail
        )
    if expected_mode == "single_point":
        evidence["static_geometry_review"] = geometry.review(segment, frame)
        evidence["output_identity"] = "see_static_geometry_review_not_proof_of_execution"
