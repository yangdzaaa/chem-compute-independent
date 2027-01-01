"""Read-only VASP band observations and follow-up input previews."""

import json
import math
from functools import lru_cache
from typing import Any
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape, quoteattr

from chem_compute_vasp.band_path import read_line_path
from chem_compute_vasp.electronic_compatibility import dipole_controls
from chem_compute_vasp.electronic_descriptors import VerifiedFile, unchanged, verified_file
from chem_compute_vasp.electronic_field import MAX_EXPANDED_BYTES
from chem_compute_vasp.periodic_sampling import grid_problems, periodic_flags


def unknown(reason: str) -> dict[str, Any]:
    return {"type": "unknown", "gap_ev": None, "reason": reason}


def edges(table, kpoints, fermi):
    """Edges of a sampled XML band table. Occupations are fractions."""
    import numpy as np

    t = np.asarray(table, float)
    k = np.asarray(kpoints, float)
    if (
        fermi is None
        or not math.isfinite(fermi)
        or t.ndim != 3
        or t.shape[2] != 2
        or k.shape != (len(t), 3)
        or not np.isfinite(t).all()
        or not np.isfinite(k).all()
        or len(t) < 2
    ):
        return unknown("incomplete_sampling_or_reference")
    e = t[:, :, 0] - fermi
    occ = t[:, :, 1]
    if np.any((e.min(axis=0) < -1e-5) & (e.max(axis=0) > 1e-5)):
        return {"type": "metal", "gap_ev": 0.0, "reason": "sampled_band_crosses_fermi"}
    full = np.abs(occ - 1) < 1e-4
    empty = np.abs(occ) < 1e-4
    if not (full | empty).all() or not full.any(axis=1).all() or not empty.any(axis=1).all():
        return unknown("partial_occupations_or_edges_missing")
    val = np.where(full, e, -np.inf).max(axis=1)
    cond = np.where(empty, e, np.inf).min(axis=1)
    v = float(val.max())
    c = float(cond.min())
    if c <= v or v > 1e-5 or c < -1e-5:
        return unknown("ambiguous_reference_or_overlap")
    vi = np.flatnonzero(np.isclose(val, v, atol=1e-5, rtol=0))
    ci = np.flatnonzero(np.isclose(cond, c, atol=1e-5, rtol=0))
    points = {tuple(np.round(np.mod(k[i], 1), 7)) for i in vi}
    direct = any(tuple(np.round(np.mod(k[i], 1), 7)) in points for i in ci)
    return {
        "type": "direct" if direct else "indirect",
        "gap_ev": c - v,
        "minimum_direct_ev": float((cond - val).min()),
        "vbm_ev": v,
        "cbm_ev": c,
        "vbm_k_1based": (vi + 1).tolist(),
        "cbm_k_1based": (ci + 1).tolist(),
    }


class BandStream:
    """Feed pymatgen bounded XML chunks, collecting a selected projection in the same pass."""

    omitted = ("partial", "projected", "dielectricfunction", "projected_kpoints_opt", "eigenvalues_kpoints_opt")

    def __init__(self, stream, request, *, fermi_only=False, parse_eigen=True):
        self.stream = stream
        self.parser = ET.XMLParser(target=self)
        self.parts = []
        self.skip = None
        self.skip_depth = 0
        self.collect_projection = False
        self.request = request
        self.selected = {}
        self.counts = set()
        self.error = None
        self.expanded_bytes = 0
        self.fermi_only = fermi_only
        self.parse_eigen = parse_eigen
        self.fermi = None
        self.dos_fermi = None
        self.fermi_text = None
        self.standard_dos = False

    def read(self, size):
        while self.parser and not self.parts:
            block = self.stream.read(size)
            if block:
                self.expanded_bytes += len(block)
                if self.expanded_bytes > MAX_EXPANDED_BYTES:
                    raise ValueError("expanded_xml_byte_limit")
                self.parser.feed(block)
            else:
                self.parser.close()
                self.parser = None
        data = "".join(self.parts).encode()
        self.parts.clear()
        return data

    def start(self, tag, attrs):
        if self.skip is None and (
            tag in self.omitted or (self.fermi_only and tag == "dos")
            or (not self.parse_eigen and tag == "eigenvalues")
        ):
            self.skip = tag
            self.collect_projection = bool(tag == "projected" and self.request and "kpoints_opt" not in attrs.get("comment", ""))
            if tag == "dos":
                self.standard_dos = attrs.get("comment") != "kpoints_opt"
                self.dos_fermi = None
            if self.collect_projection:
                self.selected = {}
                self.counts = set()
                self.error = None
                self.fields = []
                self.stack = []
        if self.skip is None:
            self.parts.append(
                "<" + tag + "".join(f" {k}={quoteattr(v)}" for k, v in attrs.items()) + ">"
            )
            return
        self.skip_depth += 1
        if self.standard_dos and self.skip_depth == 2 and tag == "i" and attrs.get("name") == "efermi":
            self.fermi_text = []
        if self.collect_projection:
            comment = attrs.get("comment", "")
            if comment.startswith("band"):
                self.ions = 0
                self.values = []
            if tag == "r" and self.stack[-1][1].startswith("band"):
                self.ions += 1
            self.stack.append((tag, comment))
            self.text = []

    def data(self, text):
        if self.skip is None:
            self.parts.append(escape(text))
        elif self.fermi_text is not None:
            self.fermi_text.append(text)
        elif (
            self.collect_projection
            and (
                self.stack[-1][0] == "field"
                or (self.stack[-1][0] == "r" and getattr(self, "ions", 0) == self.request["atom"])
            )
        ):
            self.text.append(text)

    def end(self, tag):
        if self.skip is None:
            self.parts.append(f"</{tag}>")
            return
        if self.fermi_text is not None and self.skip_depth == 2:
            try:
                fermi = float("".join(self.fermi_text))
            except ValueError as exc:
                raise ValueError("invalid_band_fermi") from exc
            if not math.isfinite(fermi):
                raise ValueError("invalid_band_fermi")
            if self.dos_fermi is not None and self.dos_fermi != fermi:
                raise ValueError("conflicting_band_fermi")
            self.dos_fermi = fermi
            self.fermi_text = None
        if self.collect_projection:
            if not self.error:
                try:
                    self.collect(tag)
                except (ValueError, IndexError) as exc:
                    self.error = str(exc)
                    self.selected.clear()
            self.stack.pop()
        self.skip_depth -= 1
        if self.skip_depth == 0:
            if self.standard_dos:
                self.fermi = self.dos_fermi
                self.standard_dos = False
            self.skip = None
            self.collect_projection = False

    def collect(self, tag):
        if tag == "field" and self.stack[-3][0] == "projected":
            self.fields.append("".join(self.text).strip())
        elif tag == "r" and self.stack[-2][1].startswith("band") and self.text:
            self.values = "".join(self.text).split()
        elif tag == "set" and self.stack[-1][1].startswith("band"):
            key = tuple(int(c.split()[-1].replace("spin", "")) for _, c in self.stack[-3:])
            kpoints = self.request.get("kpoints_1based")
            bands = self.request.get("bands_1based")
            if (kpoints is not None and key[1] not in kpoints) or (bands is not None and key[2] not in bands):
                return
            orbital = self.request["orbital"]
            if self.fields.count(orbital) != 1 or not self.values:
                raise ValueError("missing_projection_or_atom")
            if (
                len(self.values) != len(self.fields)
                or key in self.selected
                or len(self.selected) >= 1000000
            ):
                raise ValueError("invalid_projection_table")
            self.counts.add(self.ions)
            value = float(self.values[self.fields.index(orbital)])
            if not math.isfinite(value):
                raise ValueError("invalid_projection_table")
            self.selected[key] = value


def _is_aimd(parameters):
    return parameters.get("IBRION") == 0 and parameters.get("NSW", 0) > 0


def preview(run, request):
    import numpy as np
    from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

    limits = []
    params = run.parameters
    aimd = _is_aimd(params)
    if not run.converged_electronic or (not aimd and params.get("NSW", 0) > 0 and not run.converged_ionic):
        limits.append("unconverged_parent")
    target = request["target"]
    if target != "scf" and (params.get("NSW", 0) > 0 or params.get("ICHARG", 0) >= 10):
        limits.append("require_static_scf_parent")
    if target == "bands" and (params.get("LHFCALC") or params.get("LMETAGGA")):
        limits.append("specialized_band_workflow_required")
    incar = Incar(dict(run.incar))
    structure = run.final_structure
    if aimd:
        # In VASP MD, finalpos/CONTCAR can already contain the NEXT
        # coordinates. The electronic result belongs to the evaluated frame.
        structure = run.ionic_steps[-1].get("structure") if run.ionic_steps else None
        if structure is None or structure.species != run.final_structure.species:
            limits.append("aimd_last_calculation_structure_unavailable")
        for key in (
            "TEBEG", "TEEND", "SMASS", "MDALGO", "NBLOCK", "KBLOCK", "PMASS",
            "LANGEVIN_GAMMA", "LANGEVIN_GAMMA_L", "ANDERSEN_PROB", "RANDOM_SEED",
            "NHC_NCHAINS", "NHC_PERIOD", "NHC_NRESPA", "NHC_NS",
        ):
            incar.pop(key, None)
    # The XML can declare constraints only in initialpos. Keep them attached
    # to the same ions, but never substitute initial coordinates for the result.
    if structure is not None:
        for source in (run.final_structure, getattr(run, "initial_structure", None)):
            if source is None or "selective_dynamics" not in source.site_properties:
                continue
            mask = source.site_properties["selective_dynamics"]
            existing = structure.site_properties.get("selective_dynamics")
            if structure.species != source.species or (existing is not None and not np.array_equal(existing, mask)):
                limits.append("parent_selective_dynamics_mismatch")
                break
            if existing is None:
                structure = structure.copy(site_properties={"selective_dynamics": mask})
    # VASP writes the active plane-wave cutoff as ENMAX in many XML versions.
    cutoff = params.get("ENCUT") or params.get("ENMAX") or incar.get("ENCUT")
    if cutoff is not None and math.isfinite(cutoff) and cutoff > 0:
        incar["ENCUT"] = cutoff
    for key in ("EDIFF", "NELECT", "ISPIN", "LSORBIT", "LNONCOLLINEAR", "ISMEAR", "SIGMA", "LMAXMIX", "IVDW"):
        if key in params:
            incar[key] = params[key]
    for key in (
        "EDIFFG",
        "POTIM",
        "ISIF",
        "KSPACING",
        "KGAMMA",
        "IMAGES",
        "LCLIMB",
        "IOPT",
        "ISTART",
        "ICHARG",
    ):
        incar.pop(key, None)
    incar.update(
        NSW=0, IBRION=-1, ISTART=0, ICHARG=11 if target == "bands" else 2, LCHARG=target == "scf"
    )
    outputs = ["vasprun.xml", "OUTCAR", "OSZICAR"]
    requested = set(request.get("scf_outputs", []))
    if requested and target != "scf":
        raise ValueError("scf_outputs_require_scf_target")
    if target == "scf":
        outputs.append("CHGCAR")
        if "all_electron_density" in requested:
            incar["LAECHG"] = True
            outputs.extend(["AECCAR0", "AECCAR2"])
        if "local_potential" in requested:
            incar.update(LVHAR=True, LVTOT=False)
            outputs.append("LOCPOT")
        if "elf" in requested:
            incar["LELF"] = True
            outputs.append("ELFCAR")
        if "lobster" in requested:
            incar["LWAVE"] = True
            outputs.append("WAVECAR")
    flags = periodic_flags(request.get("periodic_boundary_flags"))
    grid = None
    if target == "bands":
        policy = "static.reciprocal_line.v1"
        if {"mesh", "centering", "shift"} & request.keys():
            raise ValueError("line_mode_requires_path_without_mesh_or_shift")
        info, errors = read_line_path(request["kpath"], flags)
        endpoints = info.get("line_path")
        kp = Kpoints.from_str(request["kpath"])
        if (
            kp.style.name != "Line_mode" or info.get("coordinate_system") != "reciprocal"
            or not isinstance(endpoints, list) or len(endpoints) != len(kp.kpts)
        ):
            raise ValueError("reciprocal_line_mode_pairs_required")
        limits.extend(errors)
        incar.update(ISMEAR=0, LORBIT=11)
        outputs.append("PROCAR")
    else:
        if "kpath" in request:
            raise ValueError("band_path_requires_line_mode")
        center = request.get("centering", "Gamma")
        shift = request.get("shift", [0, 0, 0])
        mesh = request["mesh"]
        if center not in ("Gamma", "Monkhorst", "Monkhorst-Pack"):
            raise ValueError("unsupported_mesh_centering")
        if len(mesh) != 3 or any(type(n) is not int or n < 1 for n in mesh):
            raise ValueError("mesh_must_contain_three_positive_integers")
        if len(shift) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in shift):
            raise ValueError("shift_must_contain_three_finite_numbers")
        if flags is not None:
            limits.extend(grid_problems(flags, mesh, shift))
        build = Kpoints.gamma_automatic if center == "Gamma" else Kpoints.monkhorst_automatic
        kp = build(tuple(mesh), tuple(shift))
        grid = {"centering": kp.style.name, "mesh": list(mesh), "shift": list(shift)}
        policy = "static.regular_grid.v1" if center != "Gamma" or any(shift) else "static.gamma.v1"
        if target == "dos":
            incar.update(LORBIT=11, NEDOS=request["nedos"])
            outputs.append("DOSCAR")
    return {
        "target": target,
        **({"periodic_boundary_flags": flags} if flags is not None else {}),
        "blockers": limits,
        **({"kpoints": grid} if grid is not None else {}),
        "requires_matching_chgcar": target == "bands",
        "expected_artifacts": outputs,
        "potcar_titles": list(getattr(run, "potcar_symbols", [])),
        "required_artifacts": ["POSCAR", "INCAR", "KPOINTS", "POTCAR"]
        + (["CHGCAR"] if target == "bands" else []),
        "parent_parameters": {
            k: params.get(k)
            for k in ("ISPIN", "LSORBIT", "LNONCOLLINEAR", "NELECT", "ENCUT", "ENMAX", "LDAU", "LMAXMIX")
        },
        "write_policy": "preview_only_existing_directory_unchanged",
        **({"geometry_source": "last_calculation_structure"} if aimd else {}),
        "inputs": None
        if limits
        else {
            "POSCAR": Poscar(structure).get_str(),
            "KPOINTS": str(kp),
            "INCAR": str(incar),
        },
        "submitted": False,
        "mode": "preview",
        "policy": "static.aimd_frame.v1" if aimd else policy,
    }


class DosStream(BandStream):
    """Retain empty ion sets for unrequested sites so pymatgen keeps VASP index order."""

    omitted = ("projected", "dielectricfunction", "eigenvalues")

    def __init__(self, stream, ions, elements=()):
        super().__init__(stream, None)
        self.ions = ions
        self.elements = frozenset(elements)
        self.reading_atoms = False
        self.atom_symbols = []
        self.atom_column = 0
        self.atom_text = None
        self.partial = False
        self.suppress = False
        self.calculations = 0
        self.in_calculation = False
        self.dos_calculation = None

    def start(self, tag, attrs):
        if tag == "calculation":
            self.calculations += 1
            self.in_calculation = True
        elif tag == "dos" and attrs.get("comment") != "kpoints_opt" and self.skip is None:
            # Vasprun retains the last ordinary DOS, not necessarily the last ionic step.
            self.dos_calculation = self.calculations if self.in_calculation else None
        if self.elements:
            if tag == "array" and attrs.get("name") == "atoms":
                self.reading_atoms = True
            elif self.reading_atoms and tag == "rc":
                self.atom_column = 0
            elif self.reading_atoms and tag == "c":
                self.atom_column += 1
                if self.atom_column == 1:
                    self.atom_text = []
        if tag == "partial" and self.skip is None:
            self.partial = True
            self.depth = self.index = 0
        if self.partial and tag == "set":
            self.depth += 1
            if self.depth == 2:
                self.index += 1
                if self.ions is not None and self.index not in self.ions and (
                    not self.elements or (
                        self.index <= len(self.atom_symbols)
                        and self.atom_symbols[self.index - 1] not in self.elements
                    )
                ):
                    # The ion label still participates in identity validation
                    # even when its unrequested projection rows are discarded.
                    label = quoteattr(attrs["comment"]) if "comment" in attrs else None
                    self.parts.append(f"<set comment={label}/>" if label else "<set/>")
                    self.suppress = True
        if not self.suppress:
            super().start(tag, attrs)

    def data(self, text):
        if self.atom_text is not None:
            self.atom_text.append(text)
        if not self.suppress:
            super().data(text)

    def end(self, tag):
        if tag == "calculation":
            self.in_calculation = False
        if self.reading_atoms and tag == "c" and self.atom_text is not None:
            self.atom_symbols.append("".join(self.atom_text).strip())
            self.atom_text = None
        elif self.reading_atoms and tag == "array":
            self.reading_atoms = False
        if not self.suppress:
            super().end(tag)
        if self.partial and tag == "set":
            self.depth -= 1
            if self.depth == 1:
                self.suppress = False
        if tag == "partial":
            self.partial = False


def atominfo_valences(elem):
    """Read VASP's atom-type valences before pymatgen clears the element."""
    types = elem.find("array[@name='atomtypes']")
    atoms = elem.find("array[@name='atoms']")
    if types is None or atoms is None:
        return None
    type_fields = [(field.text or "").strip().lower() for field in types.findall("field")]
    atom_fields = [(field.text or "").strip().lower() for field in atoms.findall("field")]
    if "valence" not in type_fields or "atomtype" not in atom_fields:
        return None
    if type_fields.count("valence") != 1 or atom_fields.count("atomtype") != 1:
        raise ValueError("ambiguous_atomtype_valence")
    valence_column = type_fields.index("valence")
    type_column = atom_fields.index("atomtype")
    type_rows = [[(cell.text or "").strip() for cell in row.findall("c")] for row in types.findall("set/rc")]
    atom_rows = [[(cell.text or "").strip() for cell in row.findall("c")] for row in atoms.findall("set/rc")]
    values = [float(row[valence_column]) for row in type_rows]
    indices = [int(row[type_column]) for row in atom_rows]
    if not indices or any(not math.isfinite(v) or v <= 0 for v in values) or any(not 1 <= i <= len(values) for i in indices):
        raise ValueError("invalid_atomtype_valence")
    if "element" in type_fields and "element" in atom_fields:
        type_element = type_fields.index("element")
        atom_element = atom_fields.index("element")
        if any(atom[atom_element] != type_rows[i - 1][type_element] for atom, i in zip(atom_rows, indices, strict=True)):
            raise ValueError("atomtype_element_mismatch")
    return [values[i - 1] for i in indices]


def read_site_dos(path, sample, selections):
    from chem_compute_vasp.dos import dos_reader

    ions = set()
    elements = set()
    for selection in selections:
        if selection["orbital"] == "total":
            continue
        if selection.get("mapped"):
            ions.update(sample.get("site_atoms", {}).get(selection["site"], []))
        elif "atoms" in selection:
            ions.update(selection["atoms"])
        elif "element" in selection:
            elements.add(selection["element"])
        else:
            ions = None
            break

    class SelectedDos(dos_reader()):
        atom_valence_e = None
        atom_valence_issue = None

        def _parse_atominfo(self, elem):
            try:
                self.atom_valence_e = atominfo_valences(elem)
            except (IndexError, TypeError, ValueError):
                self.atom_valence_issue = "invalid_vasprun_atomtype_valence"
            return super()._parse_atominfo(elem)

        def _parse(self, stream, **kwargs):
            filtered = DosStream(stream, ions, elements)
            super()._parse(filtered, **kwargs)
            self.dos_calculation = filtered.dos_calculation
            self.dos_structure = None
            if self.dos_calculation and len(self.ionic_steps) == filtered.calculations:
                self.dos_structure = self.ionic_steps[self.dos_calculation - 1].get("structure")

    return SelectedDos(
        path,
        parse_potcar_file=False,
        parse_dos=True,
        parse_eigen=False,
        parse_projected_eigen=False,
    )


def read_band_run(path, request=None, *, parse_eigen=True, fermi_only=False):
    from pymatgen.io.vasp.outputs import Vasprun

    class BandRun(Vasprun):
        def _parse(self, stream, **kwargs):
            filtered = BandStream(stream, request, fermi_only=fermi_only, parse_eigen=parse_eigen)
            super()._parse(filtered, **kwargs)
            if fermi_only:
                self.efermi = filtered.fermi
            self.weights = filtered.selected
            self.projection_error = filtered.error
            if filtered.counts and filtered.counts != {len(self.atomic_symbols)}:
                self.projection_error = "missing_projection_or_atom"

    return BandRun(
        path, parse_potcar_file=False, parse_projected_eigen=False,
        parse_dos=not fermi_only, parse_eigen=parse_eigen,
    )


def _reference_controls(run: Any) -> tuple[float, ...]:
    """Compare the effective XML settings, including controls recorded only in INCAR."""
    params = run.parameters
    requested = getattr(run, "incar", {})

    def control(tag: str, default: float) -> float:
        return float(params.get(tag, requested.get(tag, default)))

    try:
        # Active cutoff is often written as ENMAX in the parameters section.
        cutoff = float(params["ENMAX"]) if "ENMAX" in params else control("ENCUT", 0)
        controls = (
            cutoff, control("EFIELD", 0), control("NUPDOWN", -1),
            control("LMAXMIX", 2) if params.get("LDAU") else 0,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scf_method_mismatch") from exc
    if cutoff <= 0 or not all(math.isfinite(value) for value in controls):
        raise ValueError("scf_method_mismatch")
    return controls


def _same_spinor_frame(first: list[float] | None, second: list[float] | None) -> bool:
    if first is None or second is None:
        return first is second
    # SAXIS fixes a direction, not a magnitude. Keep the sign and compare
    # transversals relatively: even a small x,y pair can change the azimuth.
    a, b = max(map(abs, first)), max(map(abs, second))
    return all(
        math.isclose(x / a, y / b, rel_tol=1e-6)
        for x, y in zip(first, second, strict=True)
    )


def spinor_axis(run: Any) -> list[float] | None:
    """Resolve explicit SAXIS only; never infer it from moments or components."""
    axis = None
    for source in (run.parameters, getattr(run, "incar", {})):
        raw = source.get("SAXIS")
        if raw is None:
            continue
        try:
            values = [float(x) for x in raw]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("invalid_saxis") from exc
        if (isinstance(raw, str) or len(values) != 3 or not all(map(math.isfinite, values))
                or not any(values)):
            raise ValueError("invalid_saxis")
        if axis is None:
            axis = values
        elif not _same_spinor_frame(axis, values):
            raise ValueError("conflicting_saxis")
    return axis


def scf_reference(run, ref):
    from pathlib import Path

    import numpy as np

    # ICHARG=12 fixes a superposition of atomic densities, not the SCF CHGCAR.
    if run.parameters.get("ICHARG") == 12:
        raise ValueError("atomic_superposition_not_scf_charge")
    parent = read_band_run(Path(ref["path"]), parse_eigen=False, fermi_only=True)
    p = parent.parameters
    if (
        not parent.converged_electronic
        or not parent.converged_ionic
        or p.get("NSW") != 0
        or p.get("ICHARG", 11) >= 10
        or parent.efermi is None
        or not math.isfinite(parent.efermi)
    ):
        raise ValueError("static_scf_reference_required")
    keys = [
        "ISPIN",
        "LSORBIT",
        "LNONCOLLINEAR",
        "GGA",
        "NELECT",
        "LDAU",
        "LHFCALC",
        "LMETAGGA",
    ]
    keys += [
        key for key in ("IVDW", "LASPH")
        if key in p or key in run.parameters
    ]
    if p.get("LSORBIT") or p.get("LNONCOLLINEAR"):
        if not _same_spinor_frame(spinor_axis(parent), spinor_axis(run)):
            raise ValueError("scf_method_mismatch")
    elif "SAXIS" in p or "SAXIS" in run.parameters:
        keys.append("SAXIS")
    # Equal EFIELD amplitudes do not establish a common potential if their
    # directions differ. EFIELD itself is checked by _reference_controls.
    scf_dipole, band_dipole = dipole_controls(parent), dipole_controls(run)
    if any(scf_dipole[k] != band_dipole[k] for k in ("LDIPOL", "IDIPOL", "DIPOL")):
        raise ValueError("scf_method_mismatch")
    if p.get("LDAU"):
        keys += ["LDAUTYPE", "LDAUU", "LDAUJ", "LDAUL"]
    if p.get("LHFCALC"):
        keys += ["AEXX", "HFSCREEN"]
    if p.get("LMETAGGA"):
        keys.append("METAGGA")
    if (
        not parent.potcar_symbols
        or parent.potcar_symbols != run.potcar_symbols
        or _reference_controls(parent) != _reference_controls(run)
        or any(p.get(k) is None or p[k] != run.parameters.get(k) for k in keys)
    ):
        raise ValueError("scf_method_mismatch")
    a, b = parent.final_structure, run.final_structure
    if (
        a.species != b.species
        or not np.allclose(a.lattice.matrix, b.lattice.matrix, rtol=0, atol=1e-5)
        or any(
            a.lattice.get_distance_and_image(x, y)[0] > 1e-5
            for x, y in zip(a.frac_coords, b.frac_coords, strict=True)
        )
    ):
        raise ValueError("scf_geometry_mismatch")
    if run.parameters.get("ICHARG", 0) < 10 and (
        run.efermi is None or not math.isclose(run.efermi, parent.efermi, rel_tol=0, abs_tol=1e-3)
    ):
        raise ValueError("scf_reference_fermi_mismatch")
    return float(parent.efermi)


def degenerate_states(channel, tolerance):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid_degeneracy_tolerance")
    groups = []
    for k, energies in enumerate(channel["energy_ev"]):
        order = sorted(range(len(energies)), key=energies.__getitem__)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and energies[order[end]] - energies[order[start]] <= tolerance:
                end += 1
            if end - start > 1:
                bands = order[start:end]
                groups.append(
                    dict(
                        k_1based=k + 1,
                        bands_1based=[i + 1 for i in bands],
                        range_ev=[energies[bands[0]], energies[bands[-1]]],
                        projection_sum=math.fsum(channel["projection"][k][i] for i in bands)
                        if "projection" in channel
                        else None,
                    )
                )
            start = end
    return groups


def _crossing_occupation_review(run: Any, data: Any, *, external: bool) -> dict[str, Any]:
    """Test only definite occupation contradictions at a sampled Fermi crossing."""
    import numpy as np

    params = run.parameters
    requested = getattr(run, "incar", {})
    skipped = {"status": "not_checked", "sampled_crossing": True}
    if external or params.get("ICHARG", 11) >= 10 or params.get("NSW") != 0:
        return {**skipped, "reason": "occupations_not_bound_to_static_fermi"}
    if (params.get("ISMEAR") not in (-1, 0)
            or params.get("NUPDOWN", requested.get("NUPDOWN", -1)) != -1
            or any(key in requested for key in ("FERWE", "FERDO"))):
        return {**skipped, "reason": "occupation_constraint_or_other_smearing"}
    weights = np.asarray(run.actual_kpoints_weights, float)
    if (weights.shape != (len(data),) or not np.all(weights > 0)
            or not math.isclose(float(weights.sum()), 1., abs_tol=1e-5)):
        return {**skipped, "reason": "positive_integration_weights_required"}
    occ = data[:, :, 1]
    if params.get("ISPIN") == 1 and not (params.get("LSORBIT") or params.get("LNONCOLLINEAR")):
        # Scalar XML fillings are per spin, unlike PROCAR populations. Do not
        # interpret 1 as full unless doubling the weighted sum recovers NELECT.
        electrons = params.get("NELECT")
        if (not electrons or not math.isclose(2 * float(weights @ occ.sum(axis=1)),
                                                electrons, abs_tol=1e-5, rel_tol=1e-5)):
            return {**skipped, "reason": "scalar_filling_normalization_unverified"}
    e = data[:, :, 0] - run.efermi
    # XML rows may round to four decimals. Ignore borderline states and
    # ordinary partial occupations. Restrict the check to crossing bands.
    above, below = e > 1e-4, e < -1e-4
    crossing = above.any(axis=0) & below.any(axis=0)
    conflict = crossing & ((above & (occ == 1.)) | (below & (occ == 0.)))
    if not conflict.any():
        return {"status": "no_definite_conflict", "sampled_crossing": True}
    k, band = np.unravel_index(conflict.argmax(), conflict.shape)
    return {
        "status": "conflict", "sampled_crossing": True, "conflict_count": int(conflict.sum()),
        "kpoint_1based": int(k + 1), "band_1based": int(band + 1),
        "energy_minus_fermi_ev": float(e[k, band]), "occupation_as_stored": float(occ[k, band]),
    }


def bands(path, item):
    import numpy as np

    run = read_band_run(path, request=item.get("projection"), fermi_only=True)
    params = run.parameters
    spinor = bool(params.get("LSORBIT") or params.get("LNONCOLLINEAR"))
    spin_count = 1 if spinor else params.get("ISPIN")
    ef = scf_reference(run, item["scf"]) if "scf" in item else run.efermi
    result = {
        "version": run.vasp_version,
        "spinor": spinor,
        "ispin": params.get("ISPIN"),
        "soc": params.get("LSORBIT"),
        "electronic_converged": bool(run.converged_electronic),
        "ionic_converged": None if _is_aimd(params) else bool(run.converged_ionic),
        "fermi_ev": ef,
        "scope": "sampled XML kpoints only",
        "reference": "E-E_F of matched SCF" if "scf" in item else "E-E_F",
        "channels": {},
    }
    if _is_aimd(params):
        result.update(
            md_steps=run.md_n_steps,
            md_requested_steps=params["NSW"],
            md_step_count_matches=run.md_n_steps == params["NSW"],
        )
    if "next" in item:
        try:
            result["preview"] = preview(run, item["next"])
        except (KeyError, ValueError, IndexError, TypeError) as exc:
            result["preview"] = {"inputs": None, "blockers": ["invalid_followup:" + str(exc)[:100]]}
    kp = np.asarray(run.actual_kpoints, float)
    if not run.eigenvalues or len(run.eigenvalues) != spin_count or ef is None:
        result["edges"] = unknown("missing_bands_spin_or_fermi")
        return result
    count = params["NBANDS"]
    if params.get("ICHARG", 0) >= 10 and "scf" not in item:
        result["reference_warning"] = "fixed_density_fermi_not_verified_against_scf"
    if item.get("kpath"):
        from pymatgen.io.vasp.inputs import Kpoints

        path_spec = Kpoints.from_str(item["kpath"])
        if (
            path_spec.style.name != "Line_mode"
            or not str(path_spec.coord_type).lower().startswith("r")
            or len(path_spec.kpts) % 2
            or path_spec.num_kpts < 2
        ):
            raise ValueError("reciprocal_line_mode_required")
        if path_spec.num_kpts * len(path_spec.kpts) // 2 != len(kp):
            raise ValueError("path_length_mismatch")
        expected = np.vstack(
            [
                np.linspace(a, b, path_spec.num_kpts)
                for a, b in zip(path_spec.kpts[::2], path_spec.kpts[1::2], strict=True)
            ]
        )
        if not np.allclose(kp - expected, np.rint(kp - expected), atol=1e-6, rtol=0):
            raise ValueError("path_coordinates_mismatch")
        result["path_verified"] = True
        lengths = np.linalg.norm(
            np.diff(
                run.final_structure.lattice.reciprocal_lattice.get_cartesian_coords(expected),
                axis=0,
            ),
            axis=1,
        )
        lengths[path_spec.num_kpts - 1 :: path_spec.num_kpts] = 0
        result["path_distance_inverse_angstrom"] = np.r_[0, np.cumsum(lengths)].tolist()
        result["segment_starts_1based"] = list(range(1, len(kp) + 1, path_spec.num_kpts))
    if len(kp) * count * spin_count > 250000:
        raise ValueError("band_table_limit")
    result.update(
        kpoints_fractional=kp.tolist(), weights=list(run.actual_kpoints_weights), nbands=count
    )
    request = item.get("projection")
    weights = {}
    if request:
        try:
            if run.projection_error:
                raise ValueError(run.projection_error)
            weights = run.weights
            if any(
                not (
                    1 <= s <= (4 if spinor else spin_count)
                    and 1 <= k <= len(kp)
                    and 1 <= b <= count
                )
                for s, k, b in weights
            ):
                raise ValueError("invalid_projection_index")
            if len(weights) != count * len(kp) * spin_count * (4 if spinor else 1):
                raise ValueError("incomplete_projection")
            result["projection"] = {
                **request,
                "element": run.atomic_symbols[request["atom"] - 1],
                "component": "scalar",
            }
        except (ValueError, IndexError) as exc:
            weights = {}
            result["projection_error"] = str(exc)
    tables = []
    for spin, data in sorted(run.eigenvalues.items(), key=lambda pair: -int(pair[0])):
        if data.shape != (len(kp), count, 2) or not np.isfinite(data).all():
            raise ValueError("incomplete_band_table")
        tables.append(data)
        label = (
            ("spinor" if spinor else "unpolarized")
            if spin_count == 1
            else ("up" if int(spin) == 1 else "down")
        )
        channel = {
            "edges": edges(data, kp, ef)
            if run.converged_electronic
            else unknown("scf_not_converged")
        }
        if channel["edges"]["type"] == "metal":
            review = _crossing_occupation_review(run, data, external="scf" in item)
            channel["occupation_review"] = review
            if review["status"] == "conflict":
                channel["edges"] = unknown("crossing_occupation_conflict")
        if weights:
            channel["projection"] = [
                [weights[len(tables), i + 1, j + 1] for j in range(count)] for i in range(len(kp))
            ]
        channel.update(energy_ev=(data[:, :, 0] - ef).tolist(), occupation=data[:, :, 1].tolist())
        if "degeneracy_ev" in item:
            channel["degenerate"] = degenerate_states(channel, item["degeneracy_ev"])
            channel["degenerate_groups"] = len(channel["degenerate"])
        result["channels"][label] = channel
    result["edges"] = (
        edges(np.concatenate(tables, axis=1), kp, ef)
        if run.converged_electronic
        else unknown("scf_not_converged")
    )
    if "reference_warning" in result:
        for entry in [result, *result["channels"].values()]:
            entry["edges"] = unknown(result["reference_warning"])
    elif any(c.get("occupation_review", {}).get("status") == "conflict"
             for c in result["channels"].values()):
        result["edges"] = unknown("crossing_occupation_conflict")
    elif spin_count == 2:
        kinds = {v["edges"]["type"] for v in result["channels"].values()}
        if "metal" in kinds and kinds.intersection({"direct", "indirect"}):
            result["spin_character"] = "sampled_half_metal"
    return result


@lru_cache(maxsize=8)
def parsed(path, digest, recipe, stamps):
    from chem_compute_vasp.electronic_many_body_input import many_body_input
    from chem_compute_vasp.electronic_response import piezoelectric, static_response
    from chem_compute_vasp.electronic_spectra import bse, gw, optics, wannier
    from chem_compute_vasp.electronic_transport import transport
    item = json.loads(recipe)
    kind = item.get("kind", "bands")
    if kind == "boltztrap2":
        from chem_compute_vasp.electronic_boltztrap2 import transport as boltztrap2_transport

        data = boltztrap2_transport(path, item, digest=digest.lower())
    else:
        reader = {
            "bands": bands, "optics": optics, "gw": gw, "bse": bse, "dfpt": static_response,
            "wannier_eig": wannier, "many_body_input": many_body_input, "piezoelectric": piezoelectric,
            "boltzwann": transport,
        }[kind]
        data = reader(path, item)
    unchanged(stamps)
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def batch(root, options, *, cache=None):
    records = []
    errors = []
    hits = 0
    ids = set()
    for item in options["samples"]:
        key = item["id"]
        if key in ids:
            raise ValueError("duplicate_sample")
        ids.add(key)
        try:
            kind = item.get("kind", "bands")
            if "photon_window_ev" in item and item.get("kind") != "optics":
                raise ValueError("photon_window_requires_optics")
            if ({"max_photon_step_ev", "optical_regime", "optical_reference", "optical_constants"} & item.keys()) and kind != "optics":
                raise ValueError("photon_grid_controls_require_optics")
            if "gw_iteration" in item and item.get("kind") != "gw":
                raise ValueError("gw_iteration_requires_gw")
            if ({"direct_gap_ev", "direct_gap_source", "direct_gap_gw", "bright_strength_min"} & item.keys()) and kind != "bse":
                raise ValueError("direct_gap_controls_require_bse")
            if "direct_gap_gw" in item and ({"direct_gap_ev", "direct_gap_source"} & item.keys()):
                raise ValueError("select_one_bse_direct_gap_reference")
            if ("input_context" in item) != (kind == "many_body_input"):
                raise ValueError("input_context_requires_many_body_input")
            if ("transport_tables" in item) != (kind == "boltzwann"):
                raise ValueError("transport_tables_require_boltzwann")
            if "transport_analysis" in item and kind not in {"boltzwann", "boltztrap2"}:
                raise ValueError("transport_analysis_requires_transport_backend")
            if "relaxation_time_fs" in item and kind != "boltztrap2":
                raise ValueError("caller_relaxation_time_requires_boltztrap2")
            stamps: tuple[VerifiedFile, ...] = (
                verified_file(
                    root, item, 1_000_000 if kind == "many_body_input" else 512_000_000,
                    incremental=cache is not None or options.get("incremental", False),
                ),
            )
            path = stamps[0][0]
            transport_source_issues = {}
            direct_gap_source_issue = None
            requested_direct_gap_gw = item.get("direct_gap_gw")
            if requested_direct_gap_gw is not None:
                try:
                    companion = verified_file(root, requested_direct_gap_gw, 512_000_000, incremental=cache is not None)
                except (OSError, ValueError) as exc:
                    direct_gap_source_issue = str(exc)[:160]
                    item = {name: value for name, value in item.items() if name != "direct_gap_gw"}
                else:
                    stamps += (companion,)
                    item = {**item, "direct_gap_gw": {**requested_direct_gap_gw, "path": str(companion[0])}}
            if "optical_reference" in item:
                reference = item["optical_reference"]
                companion = verified_file(root, reference, 512_000_000, incremental=cache is not None)
                stamps += (companion,)
                item = {**item, "optical_reference": {**reference, "path": str(companion[0])}}
            if kind == "boltzwann":
                tables = {}
                for quantity, source in item["transport_tables"].items():
                    try:
                        companion = verified_file(root, source, 32_000_000, incremental=cache is not None)
                    except (OSError, ValueError) as exc:
                        transport_source_issues[quantity] = str(exc)[:160]
                        continue
                    stamps += (companion,)
                    tables[quantity] = {**source, "path": str(companion[0])}
                requested_transport_tables = item["transport_tables"]
                item = {**item, "transport_tables": tables}
            if kind == "many_body_input":
                for role, artifact in item["input_context"].get("artifacts", {}).items():
                    if role not in ("wavecar", "waveder", "screened_kernel"):
                        raise ValueError("unexpected_many_body_artifact_role")
                    checked = verified_file(root, artifact, 512_000_000, incremental=cache is not None)
                    filename = checked[0].name
                    if role == "screened_kernel":
                        import re

                        if not re.fullmatch(r"W(?:FULL)?\d+\.tmp", filename):
                            raise ValueError("screened_kernel_filename_unrecognized")
                    elif filename != role.upper():
                        raise ValueError("many_body_artifact_filename_mismatch:" + role)
                    stamps += (checked,)
            if "scf" in item:
                stamps += (verified_file(
                    root, item["scf"], 512_000_000, incremental=options.get("incremental", False),
                ),)
                parent = stamps[1][0]
                item = {**item, "scf": {**item["scf"], "path": str(parent)}}
            before = parsed.cache_info().hits
            recipe = json.dumps(
                {k: v for k, v in item.items() if k not in ("id", "source_sha256", "path", "transport_analysis")},
                sort_keys=True,
            )

            def compute(path=path, item=item, recipe=recipe, stamps=stamps, kind=kind):
                if cache is not None and kind == "optics":
                    from chem_compute_vasp.electronic_spectra import optics

                    data = optics(path, item, cache=cache)
                    unchanged(stamps)
                    return json.dumps(data, allow_nan=False, separators=(",", ":"))
                if cache is not None and kind == "boltzwann":
                    from chem_compute_vasp.electronic_transport import transport

                    data = transport(path, item, cache=cache)
                    unchanged(stamps)
                    return json.dumps(data, allow_nan=False, separators=(",", ":"))
                if cache is not None and kind == "boltztrap2":
                    from chem_compute_vasp.electronic_boltztrap2 import (
                        transport as boltztrap2_transport,
                    )

                    data = boltztrap2_transport(path, item, digest=item["source_sha256"].lower(), cache=cache)
                    unchanged(stamps)
                    return json.dumps(data, allow_nan=False, separators=(",", ":"))
                return parsed(path, item["source_sha256"], recipe, stamps)

            version = "analysis_optics.v8" if kind == "optics" else "analysis.v7"
            if kind == "bands":
                version = "analysis_bands.v15" if "next" in item else "analysis_bands.v14"
            elif item.get("kind") == "dfpt":
                version = "analysis_static_response.v3"
            elif item.get("kind") in {"gw", "bse"}:
                version = "analysis_many_body.v6"
            elif kind == "boltzwann":
                version = "analysis_boltzwann.v6"
            elif kind == "boltztrap2":
                version = "analysis_boltztrap2.v2"
            cache_key = [version, item["source_sha256"], recipe]
            if kind == "boltzwann":
                cache_key.append(path.name)
            raw = (
                cache.get(cache_key, compute)
                if cache
                else compute()
            )
            unchanged(stamps)
            hits += int(parsed.cache_info().hits > before)
            data = json.loads(raw)
            native_carrier = data.pop("_native_carrier_reference", None)
            if requested_direct_gap_gw is not None:
                item = {**item, "direct_gap_gw": requested_direct_gap_gw}
            if direct_gap_source_issue:
                data.setdefault("issues", {})["direct_gap_gw"] = direct_gap_source_issue
                data["response_status"] = "partial"
            if transport_source_issues:
                data["issues"].update(transport_source_issues)
                data["response_status"] = "partial"
                item["transport_tables"] = requested_transport_tables | item["transport_tables"]
            if "transport_analysis" in item:
                from chem_compute_vasp.electronic_transport_references import lattice_artifact
                from chem_compute_vasp.electronic_transport_tensors import transport_page

                analysis = item["transport_analysis"]
                transport_volume = data.get("volume_angstrom3_as_reported")
                if "carrier_dos" in analysis:
                    from chem_compute_vasp.electronic_carrier_dos import carrier_reference_from_dos

                    try:
                        if "carrier_reference" in analysis:
                            raise ValueError("carrier_dos_and_carrier_reference_are_exclusive")
                        dos_recipe = analysis["carrier_dos"]
                        if transport_volume is not None:
                            if not math.isclose(dos_recipe["volume_angstrom3"], transport_volume, rel_tol=1e-6):
                                raise ValueError("carrier_dos_transport_cell_volume_mismatch")
                            dos_recipe = {"offset_to_wannier_ev": data["fermi_ev_as_reported"], **dos_recipe}
                        carrier_reference = carrier_reference_from_dos(root, dos_recipe, cache=cache)
                        if carrier_reference["target_issues"]:
                            data["issues"]["carrier_dos_targets"] = carrier_reference["target_issues"]
                            data["response_status"] = "partial"
                        analysis = {
                            **analysis,
                            "carrier_reference": carrier_reference,
                        }
                    except (OSError, ValueError) as exc:
                        data["issues"]["carrier_dos"] = str(exc)[:160]
                        data["response_status"] = "partial"
                elif native_carrier is not None:
                    analysis = {"carrier_reference": native_carrier, **analysis}
                lattice = lattice_issue = None
                if "lattice_phono3py" in analysis:
                    try:
                        lattice_recipe = analysis["lattice_phono3py"]
                        if lattice_recipe["electronic_source_sha256"].lower() != item["source_sha256"].lower():
                            raise ValueError("lattice_pair_electronic_source_mismatch")
                        lattice = lattice_artifact(root, lattice_recipe, cache=cache)
                        declared_volume = lattice_recipe.get("electronic_volume_angstrom3")
                        if declared_volume is not None and transport_volume is not None and not math.isclose(
                            declared_volume, transport_volume, rel_tol=1e-6,
                        ):
                            raise ValueError("lattice_pair_electronic_source_volume_mismatch")
                        volume = transport_volume if transport_volume is not None else declared_volume
                        primitive_volume = lattice.get("primitive_volume_angstrom3")
                        if volume is not None:
                            if primitive_volume is None:
                                raise ValueError("lattice_pair_primitive_cell_receipt_required")
                            tolerance = lattice_recipe["primitive_cell"]["volume_tolerance_angstrom3"]
                            if not math.isclose(volume, primitive_volume, abs_tol=tolerance, rel_tol=1e-12):
                                raise ValueError("lattice_pair_primitive_cell_volume_mismatch")
                            lattice["volume_pairing"] = {
                                "electronic_angstrom3": volume, "phonon_primitive_angstrom3": primitive_volume,
                                "source": "electronic_output" if transport_volume is not None else "caller_declared",
                                "tolerance_angstrom3": tolerance,
                            }
                    except (OSError, ValueError) as exc:
                        lattice = None
                        lattice_issue = str(exc)[:160]
                        data["issues"]["lattice_phono3py"] = lattice_issue
                        data["response_status"] = "partial"
                page = transport_page(
                    data["transport"], data["coordinates"], data["two_dimensional_nonperiodic_axis_as_reported"],
                    analysis, artifact=lattice, artifact_issue=lattice_issue,
                    zt_issue=data["relaxation_time_reason"],
                )
                data["transport_analysis"] = page
                data["open_circuit_thermal_conductivity_computed"] = bool(page["rows_with_open_circuit_kappa"])
                if page["reduction_issues"]:
                    data["response_status"] = "partial"
            if not options.get("detail"):
                for channel in data.get("channels", {}).values():
                    for name in ("energy_ev", "occupation", "projection", "degenerate"):
                        channel.pop(name, None)
                data.pop("kpoints_fractional", None)
                data.pop("weights", None)
                data.pop("path_distance_inverse_angstrom", None)
                for field in (
                    "quasiparticles",
                    "kpoint_blocks",
                    "transitions",
                    "photon_ev",
                    "real",
                    "imag",
                    "epsilon_real",
                    "epsilon_imag",
                    "absorption_cm_inverse",
                    "longitudinal_loss",
                    "eigenvalues_ev",
                    "coordinates",
                ):
                    data.pop(field, None)
                if data.get("born_effective_charges"):
                    data["born_effective_charges"].pop("atoms")
                for table in data.get("transport", {}).values():
                    table.pop("values")
                for table in data.get("transport_per_relaxation_time", {}).values():
                    table.pop("values")
                if "optical_constants" in data:
                    data["optical_constants"].pop("values")
            if item.get("kind", "bands") == "bands":
                actions = []
                if data.get("reference_warning"):
                    actions.append("supply_matching_static_scf")
                if data.get("projection_error"):
                    actions.append("check_atom_and_orbital_or_recompute_projected_bands")
                if data["edges"]["type"] == "unknown" and not data.get("reference_warning"):
                    actions.append("check_sampling_occupations_and_convergence")
                data["recovery"] = actions
            records.append({**item, **data})
        except Exception as exc:
            errors.append(
                {
                    "id": key,
                    "reason": str(exc)[:160],
                    "source_sha256": item["source_sha256"],
                    "recovery": "check_reciprocal_path"
                    if "path_" in str(exc)
                    else "check_response_or_recompute_dielectric"
                    if "dielectric" in str(exc)
                    else "verify_source_and_recipe",
                }
            )
    return {
        "status": "blocked"
        if not records
        else "partial"
        if errors
        or any(
            r.get("projection_error")
            or r.get("response_status") == "partial"
            or r.get("preview", {}).get("blockers")
            or r.get("edges", {}).get("type") == "unknown"
            for r in records
        )
        else "ok",
        "records": records,
        "errors": errors,
        "reused": hits,
        "disk_hits": cache.hits if cache else 0,
        "scientifically_qualified": False,
    }
