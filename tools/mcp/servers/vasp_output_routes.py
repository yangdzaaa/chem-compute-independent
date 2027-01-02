"""Existing VASP output parsing and postprocessing route selection."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from chem_compute_vasp.aimd_trajectory import parse_aimd_result, parse_poscar_counts
from chem_compute_vasp.aimd_trajectory import parse_oszicar_md as parse_oszicar_md
from chem_compute_vasp.aimd_trajectory import parse_xdatcar_steps as parse_xdatcar_steps
from chem_compute_vasp.calculation_analysis import (
    evaluate_outcar_spectrum,
    parse_slow_growth_report,
    read_outcar_spectrum,
)
from chem_compute_vasp.checkpoint_probe import scaled_lattice
from chem_compute_vasp.dos import render_vaspkit_pdos_png, vaspkit_projected_dos_sum
from chem_compute_vasp.electronic_native import parse_doscar as parse_doscar
from chem_compute_vasp.electronic_native import parse_eigenval as parse_eigenval
from chem_compute_vasp.force_metrics import parse_force_metrics
from chem_compute_vasp.input_validation import last_finite_record_float as last_finite_record_float
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.input_validation import parse_toten_energy as parse_toten_energy
from chem_compute_vasp.neb_profile import parse_neb_dat as parse_neb_dat
from chem_compute_vasp.neb_profile import sampled_neb_profile
from chem_compute_vasp.terminal_energy import local_comparison_records, oszicar_conflicts
from chem_compute_vasp.text_output import read_bounded
from chem_mcp_shared import JsonDict

from servers.vasp_incar_profiles import POSTPROCESS_INPUTS, VASP_TASK_FAMILY_MATRIX


def vasp_postprocess_route(arguments: JsonDict) -> JsonDict:
    workdir = Path(str(arguments["workdir"])).resolve()
    family = normalize_task_family(str(arguments["task_family"]))
    return build_postprocess_route(workdir, family)


def truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().strip(".").upper() in {"T", "TRUE", "1", "YES"}


def parse_neb_result(workdir: Path) -> JsonDict:
    from servers.vasp_convergence import vasp_parse_outcar_summary
    from servers.vasp_parser_snapshots import vasp_parse_oszicar

    image_dirs, profile = sampled_neb_profile(workdir, require_incar=True)
    images = []
    broken_images = []
    image_break_reasons: dict[str, list[str]] = {}
    internal_steps = {}
    for image_dir in image_dirs:
        poscar_path = image_dir / "POSCAR"
        atom_count = parse_poscar_atom_count(poscar_path) if poscar_path.exists() else None
        oszicar = (
            vasp_parse_oszicar({"path": str(image_dir / "OSZICAR")})
            if (image_dir / "OSZICAR").exists()
            else None
        )
        outcar_summary = (
            vasp_parse_outcar_summary({"path": str(image_dir / "OUTCAR"), "max_bytes": 2_000_000})
            if (image_dir / "OUTCAR").exists()
            else None
        )
        force_metrics = outcar_summary or {}
        rejected = force_metrics.get("rejected_force_table")
        max_force = force_metrics.get("max_force_ev_per_ang")
        reasons = []
        if not poscar_path.exists():
            reasons.append("missing_poscar")
        if not oszicar:
            reasons.append("missing_oszicar")
        if not (image_dir / "OUTCAR").exists():
            reasons.append("missing_outcar")
        if not oszicar or oszicar.get("last_free_energy") is None:
            reasons.append("missing_energy")
        elif rows := oszicar.get("ionic_steps"):
            row = rows[-1]
            if image_dir not in (image_dirs[0], image_dirs[-1]):
                internal_steps[image_dir.name] = row["step"]
            if oszicar.get("pending_electronic_steps"):
                reasons.append("oszicar_newer_electronic_cycle_pending")
            if (step := force_metrics.get("last_ionic_iteration")) and step != row["step"]:
                reasons.append("oszicar_outcar_step_mismatch")
            else:
                reasons.extend(oszicar_conflicts(force_metrics, row))
        xml = image_dir / "vasprun.xml"
        if outcar_summary and (xml.is_symlink() or xml.exists()):
            try:
                review, _ = local_comparison_records(
                    image_dir, force_metrics, stage="neb", expected_step=force_metrics.get("last_ionic_iteration") or 0,
                    oszicar={},
                )
            except (OSError, ValueError) as exc:
                reasons.append(str(exc))
            else:
                outcar_summary["xml_energy_review"] = review
                reasons.extend(review["blockers"])
        if rejected:
            max_force = rejected["max_force_ev_per_ang"]
            reasons.append("force_table_atom_count_mismatch")
        elif max_force is None or not force_metrics.get("latest_force_block_complete"):
            reasons.append("missing_max_force")
        if atom_count is None:
            reasons.append("poscar_atom_count_unavailable")
        elif (
            force_metrics.get("latest_force_block_complete")
            and force_metrics.get("force_row_count") != atom_count
        ):
            reasons.append("force_table_atom_count_mismatch")
        if reasons:
            broken_images.append(image_dir.name)
            image_break_reasons[image_dir.name] = reasons
        images.append(
            {
                "image": image_dir.name,
                "has_poscar": (image_dir / "POSCAR").exists(),
                "has_oszicar": (image_dir / "OSZICAR").exists(),
                "has_outcar": (image_dir / "OUTCAR").exists(),
                "last_energy": oszicar["last_free_energy"] if oszicar else None,
                "max_force": max_force,
                "outcar_summary": outcar_summary,
            }
        )
    parser_blockers = profile["parser_blockers"]
    if len(set(internal_steps.values())) > 1:
        parser_blockers.append("neb_internal_ionic_step_mismatch")
    if broken_images:
        parser_blockers.append("neb_image_outputs_incomplete")
    return {
        "status": "ok" if not parser_blockers else "partial",
        "workdir": str(workdir),
        "image_count": len(image_dirs),
        "images": images,
        **profile,
        "broken_images": broken_images,
        "image_break_reasons": image_break_reasons,
        "internal_ionic_steps": internal_steps,
    }


def parse_poscar_atom_count(path: Path) -> int | None:
    try:
        with path.open("rb") as stream:
            raw = stream.read(2_000_001)
    except OSError:
        return None
    if not raw or len(raw) > 2_000_000:
        return None
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        return None
    try:
        scaled_lattice(lines[1], lines[2:5])
    except ValueError:
        return None
    counts = parse_poscar_counts(lines[5])
    count_index = 5
    if counts is None:
        counts = parse_poscar_counts(lines[6])
        count_index = 6
    if counts is None or (count_index == 6 and len(counts) != len(lines[5].split())):
        return None

    coordinate_index = count_index + 1
    if coordinate_index >= len(lines):
        return None
    selective = lines[coordinate_index].strip().lower().startswith("s")
    if selective:
        coordinate_index += 1
    if coordinate_index >= len(lines):
        return None
    mode_fields = lines[coordinate_index].strip().lower().split()
    if not mode_fields or mode_fields[0] not in {"d", "direct", "c", "cartesian", "k", "kartesian"}:
        return None
    coordinate_index += 1
    atom_count = sum(counts)
    if atom_count > len(lines) or len(lines) < coordinate_index + atom_count:
        return None
    for line in lines[coordinate_index : coordinate_index + atom_count]:
        fields = line.split()
        if len(fields) < 3:
            return None
        try:
            coordinates = [float(value) for value in fields[:3]]
        except ValueError:
            return None
        if not all(math.isfinite(value) for value in coordinates):
            return None
        if selective and (len(fields) < 6 or any(v.upper() not in {"T", "F"} for v in fields[3:6])):
            return None
    return atom_count


def parse_max_force(text: str) -> float | None:
    return parse_force_metrics(text)["max_force_ev_per_ang"]


def parse_dos_band_result(
    workdir: Path, *, occupancy_cutoff: float | None = None, native_pair_only: bool = False,
) -> JsonDict:
    doscar = parse_doscar(workdir / "DOSCAR") if (workdir / "DOSCAR").exists() else None
    eigenval = None
    if (workdir / "EIGENVAL").is_file():
        eigenval = parse_eigenval(workdir / "EIGENVAL", occupancy_cutoff=occupancy_cutoff)
    procar_path = workdir / "PROCAR"
    has_procar = not native_pair_only and procar_path.is_file()
    procar = None
    if has_procar:
        try:
            procar = parse_procar_summary(procar_path)
        except OSError:
            procar = {"status": "unavailable", "path": str(procar_path), "reason": "procar_read_failed"}
    band_center_path = workdir / "BAND_CENTER"
    band_center = None
    if not native_pair_only and band_center_path.is_file():
        try:
            band_center = parse_vaspkit_band_centers(band_center_path)
        except OSError as exc:
            band_center = {
                "status": "unavailable",
                "source": str(band_center_path),
                "reason": str(exc),
            }
    blockers = []
    if doscar and not doscar["total_dos_complete"]:
        blockers.append("doscar_total_table_incomplete")
    if eigenval and not eigenval["band_table_complete"]:
        blockers.append("eigenval_band_table_incomplete")
    # Compare only complete, native layouts. The historical two-column DOS
    # lacks a spin convention; a single total channel can also be spinorial.
    dos_channels = (
        {3: 1, 5: 2}.get(doscar["total_dos_columns"])
        if doscar and doscar["total_dos_complete"] else None
    )
    band_channels = (
        eigenval["spin_channels"] if eigenval and eigenval["band_table_complete"] else None
    )
    layout = "unknown"
    if dos_channels is not None and band_channels is not None:
        layout = "compatible" if dos_channels == band_channels else "conflict"
        if layout == "conflict":
            blockers.append("doscar_eigenval_spin_channel_mismatch")
    return {
        "status": "partial" if blockers else "ok",
        "parser_blockers": blockers,
        "workdir": str(workdir),
        "energy_unit": "eV",
        "fermi_energy": doscar.get("fermi_energy") if doscar else None,
        "spin_layout": {
            "doscar_total_channels": dos_channels, "eigenval_channels": band_channels,
            "comparison": layout, "common_origin_verified": False,
        },
        "energy_sources": {
            "fermi_energy": "DOSCAR" if doscar and doscar["total_dos_complete"] else None,
            "vbm_cbm": "EIGENVAL_as_stored" if band_channels is not None else None,
            "band_gap": "minimum_available_same_spin_difference",
            "fundamental_band_gap": "global_cbm_minus_global_vbm",
        },
        "total_dos_complete": doscar["total_dos_complete"] if doscar else None,
        "declared_dos_point_count": doscar["declared_point_count"] if doscar else None,
        "dos_nonempty": bool(doscar and doscar["point_count"] > 0),
        "band_gap": eigenval.get("band_gap") if eigenval else None,
        "fundamental_band_gap": eigenval.get("fundamental_band_gap") if eigenval else None,
        "spin_band_gaps": eigenval.get("spin_band_gaps") if eigenval else None,
        **(
            {
                "occupancy_analysis": {
                    key: eigenval[key]
                    for key in (
                        "occupancy_cutoff",
                        "occupancy_comparison",
                        "band_table_complete",
                        "observed_band_rows",
                        "band_edge_kpoints",
                    )
                }
            }
            if eigenval
            else {}
        ),
        **({"band_centers": band_center} if band_center is not None else {}),
        "spin_channels": eigenval.get("spin_channels") if eigenval else None,
        "vbm": eigenval.get("vbm") if eigenval else None,
        "cbm": eigenval.get("cbm") if eigenval else None,
        "kpoint_count": eigenval.get("kpoint_count") if eigenval else None,
        "band_count": eigenval.get("band_count") if eigenval else None,
        "procar_present": None if native_pair_only else bool(procar and procar.get("size")),
        "procar_summary": procar,
        "sources": {
            "DOSCAR": str(workdir / "DOSCAR") if (workdir / "DOSCAR").exists() else None,
            "EIGENVAL": str(workdir / "EIGENVAL") if (workdir / "EIGENVAL").exists() else None,
            "PROCAR": str(procar_path) if has_procar else None,
        },
    }


def _collected_spectrum(workdir: Path, arguments: JsonDict) -> JsonDict:
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    hashes = arguments["source_sha256"]
    stamps = []
    blocked = {"status": "blocked", "can_promote_to_success": False}
    if "projected_dos" in arguments:
        return {**blocked, "parser_blockers": ["collected_pair_excludes_projected_dos"]}
    for name in ("DOSCAR", "EIGENVAL"):
        try:
            if (workdir / name).is_symlink():
                raise ValueError("source_symlink")
            stamps.append(verified_file(
                workdir, {"path": name, "source_sha256": hashes[name]}, incremental=True,
            ))
        except (OSError, ValueError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "source_unavailable"
            return {**blocked, "parser_blockers": [reason + ":" + name]}
    try:
        result = parse_dos_band_result(
            workdir, occupancy_cutoff=arguments.get("occupancy_cutoff"), native_pair_only=True,
        )
        unchanged(stamps)
        if any(path.is_symlink() for path, _ in stamps):
            raise ValueError("source_changed_during_read")
    except (OSError, ValueError) as exc:
        reason = str(exc) if isinstance(exc, ValueError) else "source_unavailable"
        return {**blocked, "parser_blockers": [reason]}
    return {**result, "source_sha256": hashes, "can_promote_to_success": False}


def vasp_parse_dos_band(arguments: JsonDict) -> JsonDict:
    from servers.vasp_input_compiler import _publish_vasp_compiled_inputs

    workdir = Path(arguments["workdir"]).resolve()
    if "source_sha256" in arguments:
        return _collected_spectrum(workdir, arguments)
    try:
        result = parse_dos_band_result(workdir, occupancy_cutoff=arguments.get("occupancy_cutoff"))
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    if not arguments.get("projected_dos") and "band_centers" not in result and not any(result["sources"].values()):
        return {"status": "unavailable", "parser_blockers": ["spectral_sources_missing"]}
    if selection := arguments.get("projected_dos"):
        try:
            paths = [(workdir / selection["file"]).resolve()]
            if name := selection.get("spin_down_file"):
                paths.append((workdir / name).resolve())
            if any(
                not path.is_relative_to(workdir) or not path.is_file() for path in paths
            ) or (len(paths) == 2 and paths[0].samefile(paths[1])):
                raise ValueError("distinct_pdos_files_required_under_workdir")
            channels = [vaspkit_projected_dos_sum(path, selection["orbitals"]) for path in paths]
            if len(channels) == 2 and channels[0]["energy_ev"] != channels[1]["energy_ev"]:
                raise ValueError("vaspkit_pdos_spin_grid_mismatch")
            projection = {
                "status": "ok",
                "energy_reference": "as_stored",
                "spin_convention": "as_stored",
                "channels": dict(zip(("up", "down"), channels, strict=True))
                if len(channels) == 2
                else {"input": channels[0]},
            }
            if name := selection.get("output_dat"):
                path = workdir / name
                output = path.parent.resolve() / path.name
                if (
                    not output.is_relative_to(workdir)
                    or output == workdir
                    or not output.parent.is_dir()
                ):
                    raise ValueError("pdos_output_requires_existing_parent_under_workdir")
                labels = tuple(projection["channels"])
                rows = zip(
                    channels[0]["energy_ev"],
                    *(channel["density"] for channel in channels),
                    strict=True,
                )
                table = "# Energy(eV) " + " ".join(labels) + "\n"
                table += "".join(" ".join(f"{value:.12g}" for value in row) + "\n" for row in rows)
                data = table.encode()
                publication = _publish_vasp_compiled_inputs(output.parent, {output.name: data})
                projection["artifact"] = {
                    "path": str(output),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "publication": publication,
                }
            if name := selection.get("output_png"):
                try:
                    path = workdir / name
                    output = path.parent.resolve() / path.name
                    if (
                        not output.is_relative_to(workdir)
                        or output.suffix.lower() != ".png"
                        or not output.parent.is_dir()
                        or output in paths
                    ):
                        raise ValueError("pdos_png_requires_new_png_under_workdir")
                    data = render_vaspkit_pdos_png(projection["channels"])
                    publication = _publish_vasp_compiled_inputs(output.parent, {output.name: data})
                    projection["plot_artifact"] = {
                        "path": str(output),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "publication": publication,
                        "spin_down_display": "negative_absolute",
                    }
                except (ImportError, OSError, ValueError) as exc:
                    projection["plot_artifact"] = {"status": "unavailable", "reason": str(exc)}
                    result["status"] = "partial"
            result["projected_dos"] = projection
        except (ImportError, OSError, ValueError, KeyError) as exc:
            result["projected_dos"] = {"status": "unavailable", "reason": str(exc)}
            result["status"] = "partial"
    return result


def parse_vaspkit_band_centers(path: Path) -> JsonDict:
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if re.match(r"^\s*#\s*Average\b", line):
                fields = next(handle, "").split()
                try:
                    values = list(map(float, fields[:3]))
                except ValueError:
                    break
                if len(values) == 3 and all(map(math.isfinite, values)):
                    return {
                        "status": "ok",
                        "source": str(path),
                        "averages_ev": dict(zip(("s", "p", "d"), values, strict=True)),
                    }
                break
    return {
        "status": "unavailable",
        "source": str(path),
        "reason": "band_center_average_missing_or_invalid",
    }


def parse_procar_summary(path: Path) -> JsonDict:
    limit = 2_000_000
    size = path.stat().st_size
    text = read_bounded(path, limit)
    header = re.search(
        r"^\s*#\s*of\s*k-points:\s*(\d{1,12})\s*#\s*of\s*bands:\s*(\d{1,12})"
        r"\s*#\s*of\s*ions:\s*(\d{1,12})\s*$",
        text,
        flags=re.I | re.M,
    )
    valid_header = header and all(int(value) > 0 for value in header.groups())
    projection_rows = 0
    if valid_header:
        for line in text.splitlines():
            if line.lstrip()[:3].lower() != "tot":
                continue
            fields = line.split()
            if len(fields) >= 3 and fields[0].lower() == "tot":
                try:
                    if all(math.isfinite(float(token.replace("D", "E").replace("d", "e"))) for token in fields[1:]):
                        projection_rows += 1
                except ValueError:
                    continue
    return {
        "status": "review" if valid_header else "unavailable",
        **({} if valid_header else {"reason": "procar_header_missing_or_invalid"}),
        "path": str(path),
        "size": size,
        "scope": "head_and_tail" if size > limit else "full_file_summary",
        "kpoint_count": int(header.group(1)) if header else None,
        "band_count": int(header.group(2)) if header else None,
        "ion_count": int(header.group(3)) if header else None,
        "has_projection_weights": bool(projection_rows),
        "projection_row_count": projection_rows,
    }


def vasp_parse_aimd(arguments: JsonDict) -> JsonDict:
    workdir = Path(arguments["workdir"]).resolve()
    result = parse_aimd_result(workdir, window=arguments.get("drift_window_steps"))
    if settings := arguments.get("slow_growth"):
        try:
            report = (workdir / settings.get("report", "REPORT")).resolve()
            if not report.is_relative_to(workdir) or not report.is_file():
                raise ValueError("slow_growth_report_required_under_workdir")
            result["slow_growth"] = parse_slow_growth_report(
                report,
                coordinate_count=settings["coordinate_count"],
                coordinate_index=settings["coordinate_index"],
            )
        except (OSError, ValueError, KeyError) as exc:
            result["slow_growth"] = {"status": "unavailable", "reason": str(exc)}
    return result


def _phonopy_number(value: object) -> float:
    # PyYAML may leave exponential notation as text. Booleans are not measurements.
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("invalid_phonopy_number")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid_phonopy_number") from exc
    if not math.isfinite(number):
        raise ValueError("invalid_phonopy_number")
    return number


def _mesh_thermal(path: Path, temperatures: list[float], options: JsonDict) -> JsonDict:
    import numpy as np
    import yaml
    from phonopy.phonon.thermal_properties import mode_ZPE
    from phonopy.physical_units import get_physical_units

    if path.is_symlink() or not path.is_file():
        raise ValueError("phonopy_mesh_regular_file_required")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if options.get("mesh_source_sha256", digest).lower() != digest:
        raise ValueError("phonopy_mesh_source_digest_mismatch")
    try:
        mesh = yaml.safe_load(raw)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError("invalid_mesh_yaml") from exc
    if not isinstance(mesh, dict) or mesh.get("frequency_unit", "THz") != "THz":
        raise ValueError("mesh_requires_thz")
    points, grid, atoms = mesh["phonon"], mesh["mesh"], mesh["natom"]
    if (not isinstance(grid, list) or len(grid) != 3 or any(type(n) is not int or n < 1 for n in grid)
            or not isinstance(points, list) or type(mesh["nqpoint"]) is not int
            or len(points) != mesh["nqpoint"] or type(atoms) is not int or atoms < 1):
        raise ValueError("invalid_mesh_dimensions")
    weights, bands, positions = [], [], {}
    for point in points:
        if not isinstance(point["q-position"], list) or not isinstance(point["band"], list):
            raise ValueError("invalid_q_point_or_mode_coverage")
        q = tuple(round(_phonopy_number(x) % 1, 10) % 1 for x in point["q-position"])
        weight = point["weight"]
        modes = [_phonopy_number(b["frequency"]) for b in point["band"]]
        if (len(q) != 3 or not all(map(math.isfinite, q)) or q in positions
                or type(weight) is not int or weight < 1 or len(modes) != 3 * atoms):
            raise ValueError("invalid_q_point_or_mode_coverage")
        if modes.count(0) > (3 if not any(q) else 0):
            raise ValueError("unresolved_zero_modes")
        positions[q] = weight
        weights.append(weight)
        bands.append(modes)
    if sum(weights) != math.prod(grid):
        raise ValueError("mesh_weight_sum_mismatch")
    frequencies = np.asarray(bands)
    result = dict(mesh=grid, source_sha256=digest, maximum_thz=float(frequencies.max()),
                  frequency_unit="THz", phase_stability_verified=False,
                  normalization="per_primitive_cell", minimum_thz=float(frequencies.min()),
                  imaginary_modes=int((frequencies < 0).sum()),
                  excluded_gamma_zero_modes=int((frequencies == 0).sum()),
                  scope="sampled_q_points_only", mesh_convergence_verified=False)
    if options.get("bind_primitive_lattice"):
        lattice = np.asarray(mesh.get("lattice"), dtype=float)
        if (lattice.shape != (3, 3) or not np.isfinite(lattice).all()
                or str(mesh.get("length_unit", "angstrom")).lower() != "angstrom"):
            raise ValueError("phonopy_mesh_primitive_lattice_missing")
        result["primitive_lattice_angstrom"] = lattice.tolist()
    if options.get("_qha_identity"):
        # These are observations from the same hash-checked bytes, not a second read.
        result["_points"] = mesh.get("points")
        result["_sampling"] = positions
        result["_natom"] = atoms
        if result["imaginary_modes"]:
            return dict(result, status="blocked", blockers=["imaginary_modes_on_mesh"])
    if result["imaginary_modes"]:
        projections = []
        for point in points:
            for index, band in enumerate(point["band"], 1):
                if float(band["frequency"]) >= 0:
                    continue
                row = dict(q=point["q-position"], band=index, frequency_thz=float(band["frequency"]),
                           status="missing_eigenvector")
                if "eigenvector" in band:
                    vector = np.asarray(band["eigenvector"], dtype=float)
                    if vector.shape != (atoms,3,2) or not np.isfinite(vector).all():
                        raise ValueError("invalid_complex_mode_shape")
                    atom_weights = np.square(vector).sum(axis=(1,2))
                    if not 0 < atom_weights.sum() < math.inf:
                        raise ValueError("invalid_complex_mode_norm")
                    row.update(status="normalized_squared_eigenvector",
                               atom_weights=(atom_weights / atom_weights.sum()).tolist())
                projections.append(row)
        result["imaginary_projections"] = projections
        return dict(result, status="blocked", blockers=["imaginary_modes_on_mesh"])
    positive = frequencies > 0
    threshold = options.get("soft_mode_threshold_thz", 0)
    result.update(soft_mode_threshold_thz=threshold, energy_unit="eV/primitive_cell")
    if np.any(positive & (frequencies <= threshold)):
        return dict(result, status="blocked", blockers=["soft_modes_require_anharmonic_review"])
    pressure_fields = {}
    if "pressure_gpa" in options:
        from scipy.constants import electron_volt

        pressure = options["pressure_gpa"]
        lattice = np.asarray(mesh.get("lattice"), dtype=float)
        if (lattice.shape != (3, 3) or not np.isfinite(lattice).all()
                or str(mesh.get("length_unit", "angstrom")).lower() != "angstrom"):
            raise ValueError("pressure_term_requires_mesh_primitive_lattice")
        volume = float(abs(np.linalg.det(lattice)))
        if not math.isfinite(pressure) or not 0 < volume < math.inf:
            raise ValueError("invalid_pressure_or_primitive_volume")
        pv_ev = float(pressure * volume * 1e-21 / electron_volt)
        if not math.isfinite(pv_ev):
            raise ValueError("pressure_term_outside_numeric_range")
        pressure_fields = {"pressure_gpa": pressure, "primitive_volume_angstrom3": volume,
                           "pv_ev": pv_ev, "pressure_scope": "fixed_volume_no_volume_minimization"}
    energies = frequencies[positive] * get_physical_units().THzToEv
    if not energies.size:
        raise ValueError("no_positive_modes")
    factors = np.broadcast_to(np.asarray(weights)[:, None], frequencies.shape)[positive] / sum(weights)
    zpe = float(factors @ mode_ZPE(0, energies))
    kb = get_physical_units().KB

    def thermal_terms(temperature: float) -> tuple[float, float, float]:
        # Phonopy mode_F, mode_S and mode_cv in exp(-x) form. Neither exp(x)
        # nor sinh(x/2) is representable for all modes at low temperature.
        kt = kb * temperature
        if not kt:
            return zpe, 0.0, 0.0
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            x = energies / kt
            half = np.exp(-0.5 * x)
            denominator = -np.expm1(-x)
            log_term = np.log(denominator)
            amplitude = np.multiply(x, half, out=np.zeros_like(x), where=np.isfinite(x)) / denominator
            free = zpe + kt * float(factors @ log_term)
            entropy = kb * float(factors @ (amplitude * half - log_term))
            cv = kb * float(factors @ (amplitude * amplitude))
        return free, entropy, cv

    rows = []
    for t in temperatures:
        if not 0 <= t < math.inf:
            raise ValueError("invalid_temperature")
        free, entropy, cv = thermal_terms(t)
        internal = free + t * entropy
        if not all(map(math.isfinite, (free, entropy, cv, internal))):
            raise ValueError("thermal_terms_outside_numeric_range")
        rows.append(dict(temperature_k=t, helmholtz_ev=free, entropy_ev_k=entropy,
                         internal_energy_ev=internal, heat_capacity_ev_k=cv))
        if pressure_fields:
            enthalpic_free_energy = free + pressure_fields["pv_ev"]
            enthalpy = internal + pressure_fields["pv_ev"]
            if not all(map(math.isfinite, (enthalpic_free_energy, enthalpy))):
                raise ValueError("free_energy_plus_pressure_term_outside_numeric_range")
            rows[-1]["helmholtz_plus_pv_ev"] = enthalpic_free_energy
            rows[-1]["vibrational_internal_energy_plus_pv_ev"] = enthalpy
    series = sorted(rows, key=lambda r: r["temperature_k"])
    axis = [r["temperature_k"] for r in series]
    free_values = [r["helmholtz_ev"] for r in series]
    interpolation = []
    blockers = []
    for t in options.get("interpolate_k", []):
        item = dict(temperature_k=t, status="outside_range")
        if axis[0] <= t <= axis[-1]:
            lo = max(v for v in axis if v <= t)
            hi = min(v for v in axis if v >= t)
            item["bracket_k"] = [lo,hi]
            if any(lo <= x <= hi for x in options.get("phase_boundaries_k", [])):
                item["status"] = "crosses_phase_boundary"
                blockers.append(item["status"])
                interpolation.append(item)
                continue
            value = float(np.interp(t, axis, free_values))
            direct = thermal_terms(t)[0]
            if not math.isfinite(direct):
                raise ValueError("interpolation_check_outside_numeric_range")
            item.update(status="linear", helmholtz_ev=value, direct_ev=direct, error_ev=value-direct)
            if abs(value-direct) > options.get("max_interpolation_error_ev", math.inf):
                item["status"] = "interpolation_error_exceeded"
                item.pop("helmholtz_ev")
                blockers.append(item["status"])
        else:
            blockers.append(item["status"])
        interpolation.append(item)
    return dict(result, **pressure_fields, status="partial" if blockers else "review",
                blockers=blockers, zero_point_energy_ev=zpe, thermal_rows=rows,
                interpolation=interpolation)


def _configuration_statistics(spec: JsonDict) -> JsonDict:
    import numpy as np
    from scipy.constants import Boltzmann, electron_volt
    from scipy.special import logsumexp

    temperature = spec["temperature_k"]
    reference = spec["reference_ref"]
    states = spec["states"]
    energies = np.asarray([row["free_energy_ev_per_cell"] for row in states])
    if (not reference.strip() or not all(row["source_ref"].strip() for row in states)
            or len({row["id"] for row in states}) != len(states) or not np.isfinite(energies).all()):
        raise ValueError("invalid_configurational_state_or_reference")
    kt = (Boltzmann / electron_volt) * temperature
    if not 0 < kt < math.inf:
        raise ValueError("invalid_configurational_temperature")
    zero = float(energies.min())
    terms = np.log([row["degeneracy"] for row in states]) - (energies - zero) / kt
    partition = float(logsumexp(terms))
    weights = np.exp(terms - partition)
    free_energy = zero - kt * partition
    mean_state_free_energy = float(weights @ energies)
    if not all(map(math.isfinite, (free_energy, mean_state_free_energy))):
        raise ValueError("configurational_terms_outside_numeric_range")
    return {
        "status": "review", "temperature_k": temperature, "reference_ref": reference,
        "scope": "declared_discrete_configurations_of_one_cell",
        "free_energy_ev_per_cell": free_energy,
        "mean_state_free_energy_ev_per_cell": mean_state_free_energy,
        "configurational_entropy_ev_per_cell_k": (mean_state_free_energy - free_energy) / temperature,
        "populations": [dict(row, population=float(probability)) for row, probability in zip(states, weights, strict=True)],
    }


def _state_mode_review(observation: JsonDict, arguments: JsonDict) -> JsonDict:
    """Check the requested OUTCAR mode signature, never a saddle or connectivity."""
    expected = arguments["expected_mode_count"]
    imaginary = int(arguments["transition_state"])
    issues = list(observation["mode_blockers"])
    if not observation["execution_verified"]:
        issues.append("frequency_outcar_incomplete_changed_or_unconverged")
    if observation["observed_mode_count"] != expected:
        issues.append("frequency_mode_count_mismatch")
    if observation["imaginary_mode_count"] != imaginary:
        issues.append("unexpected_imaginary_mode_count")
    if observation["zero_mode_count"]:
        issues.append("zero_frequency_requires_explicit_method")
    return {
        "status": "blocked" if issues else "counts_match",
        "source": observation["source"],
        "expected_mode_count": expected,
        "expected_imaginary_mode_count": imaginary,
        "observed_mode_count": observation["observed_mode_count"],
        "imaginary_modes_cm1": observation["imaginary_modes_cm1"],
        "blockers": list(dict.fromkeys(issues)),
        "mode_direction_verified": False,
        "saddle_verified": False,
    }


def _outcar_mode_table(result: JsonDict, summary: JsonDict, arguments: JsonDict) -> JsonDict:
    import csv
    from io import StringIO

    observed = result.get("outcar_frequency_summary") or {}
    thermal = result.get("harmonic_thermochemistry") or {}
    state = result.get("state_mode_review") or {}
    limit = arguments.get("soft_mode_threshold_thz")
    records = summary.get("frequency_rows", [])
    output: JsonDict = {
        "source": observed.get("source"), "outcar_sha256": summary.get("source_sha256"),
        "execution_verified": bool(observed.get("execution_verified")),
        "mode_blockers": state.get("blockers", observed.get("mode_blockers", [])),
        "thermal_status": thermal.get("status", "not_requested"),
        "thermal_reason": thermal.get("reason"), "soft_mode_threshold_thz": limit,
        "row_count": len(records), "truncated": bool(summary.get("frequency_rows_truncated")),
    }
    if not records:
        return dict(output, status="unavailable", reason=observed.get("reason", "no_readable_outcar_modes"))
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(("mode_index", "marker", "printed_thz", "printed_cm1", "printed_mev",
                     "signed_cm1", "imaginary", "zero", "soft_positive", "thermal_use"))
    for index, marker, thz, cm1, mev, signed in records:
        use = output["thermal_status"]
        if use == "computed":
            use = "excluded_imaginary" if index in thermal["excluded_imaginary_mode_indices"] else "included"
        writer.writerow((index, marker, thz, cm1, mev, signed, signed < 0, signed == 0,
                         None if limit is None else signed > 0 and 0 < thz <= limit, use))
    text = table.getvalue()
    return dict(output, status="partial" if output["truncated"] else "observed",
                csv=text, csv_sha256=hashlib.sha256(text.encode()).hexdigest())


def vasp_parse_phonon(arguments: JsonDict) -> JsonDict:
    from servers.vasp_compute_audit import find_frequency_outcar, observe_frequency_outcar

    workdir = Path(arguments["workdir"]).resolve()
    if spec := arguments.get("qha"):
        if arguments.keys() - {"workdir", "qha"}:
            raise ValueError("qha_requires_separate_call")
        try:
            from chem_compute_vasp.modeling.phonon_qha import solve_qha

            return solve_qha(spec, workdir=workdir, mesh_reader=_mesh_thermal)
        except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError) as exc:
            return {"status": "unavailable", "reason": str(exc), "scientific_qualification_status": "not_evaluated"}
    if spec := arguments.get("native_force_series"):
        from chem_compute_vasp.modeling.phonon_native import solve_collected_phonons

        if arguments.keys() - {"workdir", "native_force_series"}:
            raise ValueError("native_force_series_requires_separate_call")
        try:
            return solve_collected_phonons(workdir, spec)
        except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError) as exc:
            return {"status": "unavailable", "reason": str(exc), "scientific_qualification_status": "not_evaluated"}
    result = parse_phonon_result(workdir)
    if spec := arguments.get("phono3py"):
        try:
            from chem_compute_vasp.phonon_transport import read_thermal_conductivity

            transport = read_thermal_conductivity(workdir, spec)
            if check := spec.get("harmonic_mesh"):
                try:
                    _review_transport_harmonic_mesh(workdir, transport, check)
                except (ImportError, OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
                    # A failed independent harmonic check blocks reuse of the
                    # transport result but does not invalidate the tensor bytes.
                    transport.update(status="blocked", reason=str(exc),
                                     harmonic_mesh={"status": "unavailable", "blockers": [str(exc)]})
            result["phono3py"] = transport
            if transport["status"] != "review":
                result["status"] = "partial"
        except (ImportError, OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
            result["phono3py"] = {"status": "unavailable", "reason": str(exc)}
            result["status"] = "partial"
    if spec := arguments.get("configuration_statistics"):
        try:
            result["configuration_statistics"] = _configuration_statistics(spec)
        except (ValueError, ArithmeticError) as exc:
            result["configuration_statistics"] = {"status": "unavailable", "reason": str(exc)}
            result["status"] = "partial"
    if temperatures := arguments.get("mesh_temperatures_k"):
        try:
            result["mesh_review"] = _mesh_thermal(workdir / "mesh.yaml", temperatures, arguments)
        except (ImportError, OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
            result["mesh_review"] = {"status": "unavailable", "blockers": [str(exc)]}
        if result["mesh_review"]["blockers"]:
            result["status"] = "partial"
    if sources := arguments.get("frequency_outcars"):
        observations = []
        for name in sources:
            try:
                path = (workdir / name).resolve()
                if (
                    not path.is_relative_to(workdir)
                    or not path.is_file()
                    or not path.stat().st_size
                ):
                    raise ValueError("frequency_outcar_required_under_workdir")
                observations.append({"requested_source": name, **observe_frequency_outcar(path)})
            except (OSError, ValueError) as exc:
                observations.append(
                    {"requested_source": name, "status": "unavailable", "reason": str(exc)}
                )
        result["outcar_frequency_summaries"] = observations
        if any(item["status"] == "unavailable" for item in observations):
            result["status"] = "partial"
    check_state = "transition_state" in arguments and "expected_mode_count" in arguments
    export = bool(arguments.get("include_mode_csv"))
    summary: JsonDict = {}
    try:
        if name := arguments.get("frequency_outcar"):
            outcar = (workdir / name).resolve()
            if not outcar.is_relative_to(workdir):
                raise ValueError("frequency_outcar_required_under_workdir")
        else:
            outcar = find_frequency_outcar(
                workdir,
                ("vib/OUTCAR", "vib/OUTCAR-", "OUTCAR", "OUTCAR-"),
            )
        if outcar is None:
            if "temperature_k" not in arguments and not check_state and not export:
                if (result["spectrum_source_issues"] and not result["frequency_count"]
                        and not result["force_constants_present"] and not arguments.keys() - {"workdir"}):
                    result["status"] = "unavailable"
                return result
            raise ValueError("frequency_outcar_missing")
        try:
            if "temperature_k" in arguments:
                spectrum = read_outcar_spectrum(outcar, summary_out=summary, capture_frequency_rows=export)
        finally:
            if export and (not summary or summary.get("run_header_count", 0) > 1):
                from chem_compute_vasp.text_output import stream_outcar_summary

                # A failed thermal parse may not return a summary. Keep the
                # independently readable records of the last run for review.
                summary = stream_outcar_summary(outcar, capture_initial_geometry=True, capture_frequency_rows=True)
            observation = observe_frequency_outcar(outcar, summary=summary or None)
            result["outcar_frequency_summary"] = observation
            if check_state:
                review = _state_mode_review(observation, arguments)
                result["state_mode_review"] = review
                if review["blockers"]:
                    result["status"] = "partial"
            if not result["frequency_count"] and observation["observed_mode_count"]:
                from chem_compute_vasp.text_output import _THZ_TO_CM1

                result.update(
                    frequency_source=outcar.name,
                    frequency_count=observation["observed_mode_count"],
                    imaginary_mode_count=observation["imaginary_mode_count"],
                    zero_mode_count=observation["zero_mode_count"],
                    min_frequency=observation["min_frequency_cm1"] / _THZ_TO_CM1,
                    imaginary_modes=[value / _THZ_TO_CM1 for value in observation["imaginary_modes_cm1"]],
                    spectrum_review=observation["observation"],
                )
        if "temperature_k" in arguments:
            if conflicts := (observation.get("displacement_review") or {}).get("blockers"):
                raise ValueError(conflicts[0])
            result["harmonic_thermochemistry"] = evaluate_outcar_spectrum(
                spectrum,
                temperature=arguments["temperature_k"],
                expected_mode_count=arguments["expected_mode_count"],
                transition_state=arguments.get("transition_state", False),
            )
            result["harmonic_thermochemistry"]["zero_point_scope"] = observation["zero_point_scope"]
    except (ImportError, KeyError, OSError, ValueError) as exc:
        key = (
            "harmonic_thermochemistry"
            if "temperature_k" in arguments
            else "outcar_frequency_summary"
        )
        result[key] = {"status": "unavailable", "reason": str(exc)}
        result["status"] = "partial"
    if export:
        table = _outcar_mode_table(result, summary, arguments)
        result["outcar_mode_table"] = table
        if table["status"] != "observed" or table["mode_blockers"] or not table["execution_verified"]:
            result["status"] = "partial"
    return result


def _review_transport_harmonic_mesh(workdir: Path, report: JsonDict, check: JsonDict) -> None:
    import numpy as np

    if "primitive_cell" not in report:
        raise ValueError("phono3py_harmonic_mesh_requires_bound_primitive_cell")
    source = workdir / "mesh.yaml"
    if not source.resolve().is_relative_to(workdir) or not source.is_file() or source.is_symlink():
        raise ValueError("phono3py_harmonic_mesh_missing")
    mesh = _mesh_thermal(source, [0], {
        "mesh_source_sha256": check["source_sha256"],
        "soft_mode_threshold_thz": check["soft_mode_threshold_thz"],
        "bind_primitive_lattice": True,
    })
    lattice = report["primitive_cell"]["primitive_lattice_angstrom"]
    if not np.allclose(mesh["primitive_lattice_angstrom"], lattice, rtol=0, atol=check["lattice_tolerance_angstrom"]):
        raise ValueError("phono3py_harmonic_primitive_lattice_mismatch")
    blockers = list(mesh["blockers"])
    if "maximum_frequency_thz" in check and mesh["maximum_thz"] > check["maximum_frequency_thz"]:
        blockers.append("phonopy_mesh_maximum_frequency_exceeded")
    report["harmonic_mesh"] = {key: mesh[key] for key in (
        "scope", "mesh", "source_sha256", "minimum_thz", "maximum_thz", "imaginary_modes",
    )}
    report["harmonic_mesh"].update(status="blocked" if blockers else "review", blockers=blockers)
    if blockers:
        report["status"] = "blocked"


def parse_phonon_result(workdir: Path) -> JsonDict:
    force_constants = workdir / "FORCE_CONSTANTS"
    issues = {}
    frequencies: list[float] = []
    source = None
    for name in ("phonopy.yaml", "band.yaml"):
        path = workdir / name
        try:
            if path.is_symlink():
                raise ValueError("symlink_not_supported")
            if not path.exists():
                continue
            if not path.is_file():
                raise ValueError("regular_file_required")
            frequencies = parse_phonopy_frequencies(path)
            source = path
            if frequencies:
                break
        except (OSError, ValueError) as exc:
            issues[name] = str(exc)
    imaginary = [value for value in frequencies if value < 0]
    zeros = frequencies.count(0.0)
    return {
        "status": "ok",
        "workdir": str(workdir),
        "force_constants_present": _usable_postprocess_input(force_constants),
        "phonopy_yaml": str(source) if source else None,
        "spectrum_source_issues": issues,
        "frequency_count": len(frequencies),
        "frequency_source": source.name if source and frequencies else None,
        "frequency_unit": "THz",
        "spectrum_review": "missing" if not frequencies else (
            "imaginary_modes_observed" if imaginary else
            "zero_modes_observed" if zeros else "no_imaginary_modes_observed"
        ),
        "zero_mode_count": zeros,
        "imaginary_mode_count": len(imaginary),
        "min_frequency": min(frequencies) if frequencies else None,
        "imaginary_modes": imaginary[:20],
    }


def parse_phonopy_frequencies(path: Path) -> list[float]:
    """Read phonopy band rows or a flat export of frequency scalars in THz."""
    import yaml

    # A phonopy.yaml can be a force-constant dump without a spectrum.
    # Avoid constructing that entire object just to fall back to band.yaml.
    with path.open(encoding="utf-8") as stream:
        key = re.compile(r"""\bfrequency\b["']?\s*:""")
        if not any("frequency" in line and key.search(line) for line in stream):
            return []
        stream.seek(0)
        try:
            data = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        except (yaml.YAMLError, RecursionError) as exc:
            raise ValueError("invalid_phonopy_yaml") from exc
        if not isinstance(data, dict):
            raise ValueError("invalid_phonopy_spectrum")
        if data.get("frequency_unit", "THz") != "THz":
            raise ValueError("phonopy_spectrum_requires_thz")
        if "phonon" not in data:
            if "frequency" not in data:
                return []
            # Legacy exports repeat the same scalar key, which a mapping loses.
            stream.seek(0)
            return [_phonopy_number(line.split(":", 1)[1].split("#", 1)[0])
                    for line in stream if line.lstrip().startswith("frequency:")]
    points = data["phonon"]
    atoms, count = data.get("natom"), data.get("nqpoint")
    if (not isinstance(points, list) or not points or (count is not None and (
            type(count) is not int or count != len(points)))
            or (atoms is not None and (type(atoms) is not int or atoms <= 0))):
        raise ValueError("invalid_phonopy_spectrum_dimensions")
    frequencies: list[float] = []
    for point in points:
        bands = point.get("band") if isinstance(point, dict) else None
        if (not isinstance(bands, list) or not bands or (atoms and len(bands) != 3 * atoms)
                or any(not isinstance(band, dict) or "frequency" not in band for band in bands)):
            raise ValueError("incomplete_phonopy_spectrum")
        frequencies.extend(_phonopy_number(band["frequency"]) for band in bands)
    return frequencies


def _elastic_tensor(text: str, summary: JsonDict) -> JsonDict | None:
    import numpy as np

    blocks = re.split(r"(?im)^\s*TOTAL\s+ELASTIC\s+MODULI\s*", text)
    if len(blocks) == 1:
        return None
    try:
        if (not summary["completed"] or summary["truncated"] or summary["error_markers"]
                or not summary["electronic_cycles"]["all_cycles_converged"]
                or not re.search(r"general timing and accounting informations|voluntary context switches",
                                 blocks[-1], re.I)):
            raise ValueError("elastic_execution_incomplete")
        lines = [line.split() for line in blocks[-1].splitlines()[:12] if line.strip().strip("-")]
        if lines[0][0].lower() != "(kbar)":
            raise ValueError("elastic_unit_requires_kbar")
        order = ["XX", "YY", "ZZ", "YZ", "ZX", "XY"]
        labels = lines[1][1:]
        rows = lines[2:8]
        if sorted(labels) != sorted(order) or [r[0] for r in rows] != labels:
            raise ValueError("incomplete_elastic_tensor")
        matrix = np.asarray([r[1:] for r in rows], dtype=float) / 10
        if matrix.shape != (6, 6) or not np.isfinite(matrix).all():
            raise ValueError("invalid_elastic_components")
        index = [labels.index(k) for k in order]
        matrix = matrix[np.ix_(index, index)]
        asymmetry = float(np.abs(matrix - matrix.T).max())
        result = dict(voigt_order=order, stiffness_gpa=matrix.tolist(), source_unit="kBar",
                      max_asymmetry_gpa=asymmetry, scope="zero_external_stress_linear_elasticity")
        if asymmetry > 1e-8:
            return dict(result, status="blocked", blockers=["asymmetric_stiffness"])
        eig = np.linalg.eigvalsh(matrix)
        result["eigenvalues_gpa"] = eig.tolist()
        if eig[0] <= 0:
            return dict(result, status="blocked", blockers=["non_positive_stiffness"])
        from pymatgen.core.elasticity.elastic import ElasticTensor

        tensor = ElasticTensor.from_voigt(matrix)
        return dict(result, status="review", blockers=[], bulk_voigt_gpa=float(tensor.k_voigt),
                    shear_voigt_gpa=float(tensor.g_voigt))
    except (IndexError, ValueError, ImportError, np.linalg.LinAlgError) as exc:
        return {"status": "unavailable", "blockers": [str(exc)]}


_VOLUME_MARKER = r"volume[ \t]+of[ \t]+cell[ \t]*:"


class _ElasticReadback:
    """Observe the reference before strain/displacement steps, even outside the tail."""

    _cycle = re.compile(r"Iteration\s+(\d+)\(\s*1\)")

    def __init__(self) -> None:
        from collections import deque

        self.tail: deque[str] = deque(maxlen=2)
        self.ibrion: int | None = None
        self.reference: JsonDict = {}
        self.reference_closed = False

    def consume(self, block: str) -> None:
        self.tail.append(block)
        if self.reference_closed:
            return
        for match in re.finditer(r"(?im)^[ \t]*IBRION\s*=\s*(-?\d+)\b", block):
            self.ibrion = int(match[1])
        start = 0
        for match in self._cycle.finditer(block):
            if self.reference or int(match[1]) != 1:
                self.reference_closed = True
                block = block[:match.start()]
                break
            self.reference["iteration"] = 1
            start = match.end()
        if not self.reference:
            return
        text = block[start:]
        if "in kB" in text:
            self.reference["stress_kb"] = parse_stress_kb(text)
        if "external pressure" in text:
            self.reference["external_pressure_kb"] = last_finite_record_float(text, r"external pressure\s*=")
        if re.search(_VOLUME_MARKER, text, re.I):
            self.reference["volume_angstrom3"] = last_finite_record_float(text, _VOLUME_MARKER)
        if "TOTEN" in text:
            self.reference["energy_ev"] = parse_toten_energy(text)


def _review_tensor_reference(tensor: JsonDict, reference: JsonDict) -> None:
    """A raw response matrix does not certify unloaded mechanical stability."""
    stress = reference.get("stress_kb")
    pressure = reference.get("external_pressure_kb")
    if pressure or (stress and any(stress)):
        reason = "nonzero_reference_stress"
    elif not stress:
        reason = "reference_stress_unknown"
    else:
        return
    tensor["scope"] = "elastic_response_at_reference_state"
    if tensor["status"] == "review":
        tensor["blockers"].append(reason)


def parse_elastic_eos_result(workdir: Path, *, fit: str | None = None) -> JsonDict:
    from chem_compute_vasp.text_output import stream_outcar_summary

    candidate_dirs = [workdir]
    rows = []
    retry = []
    for child in sorted(workdir.iterdir()):
        if child.is_symlink():
            if fit and child.is_dir():
                retry.append(child.name)
        elif child.is_dir():
            candidate_dirs.append(child)
    settings = None
    for directory in candidate_dirs:
        outcar = directory / "OUTCAR"
        if outcar.is_symlink() or not outcar.is_file():
            if fit and (outcar.is_symlink() or (directory != workdir and (directory / "POSCAR").exists())):
                retry.append(directory.name)
            continue
        # Read stress, volume and energy from the same byte stream as the digest.
        # The last block may be a single line. Retain the end of its predecessor.
        readback = _ElasticReadback()
        summary = stream_outcar_summary(outcar, observe=readback.consume)
        text = "".join(readback.tail)
        if len(text) > 2_000_000:
            text = text[-2_000_000:].partition("\n")[2]
        run = re.split(r"(?im)^[ \t]*vasp\.\d", text)[-1]
        final_cycle = re.split(r"(?i)Iteration\s+\d+\(\s*1\)", run)[-1]
        # A volume may precede the first electronic iteration, but a new
        # volume without a subsequent energy must not borrow an older TOTEN.
        energy = parse_toten_energy(re.split(_VOLUME_MARKER, final_cycle, flags=re.I)[-1])
        rows.append(
            {
                "label": directory.name,
                "path": str(outcar),
                "volume": last_finite_record_float(run, _VOLUME_MARKER),
                "energy": energy,
                "stress_kb": parse_stress_kb(final_cycle),
            }
        )
        row = rows[-1]
        row["outcar_sha256"] = summary["source_sha256"]
        row["stress_review"] = "unavailable"
        single_run = summary["source_unchanged"] and summary["run_header_count"] <= 1
        tensor = _elastic_tensor(final_cycle, summary) if single_run else None
        ibrion = summary["ionic_settings"].get("IBRION", readback.ibrion)
        response = ibrion in {5, 6, 7, 8} or tensor is not None
        if response:
            # A final strained configuration is neither the reference nor an EOS point.
            reference = readback.reference if single_run else {}
            row.update(energy=None, volume=None, stress_kb=None, reference_state=reference,
                       eos_exclusion="independent_static_volume_point_required")
            if tensor is not None:
                if "stiffness_gpa" in tensor:
                    _review_tensor_reference(tensor, reference)
                row["elastic_tensor"] = tensor
        elif not single_run:
            row["eos_exclusion"] = "volume_point_changed_or_restarted"
        if (single_run and row["stress_kb"] and summary["completed"] and not summary["truncated"]
                and re.search(r"general timing and accounting informations|voluntary context switches", final_cycle, re.I)
                and not summary["error_markers"] and summary["electronic_cycles"]["all_cycles_converged"]):
            xx, yy, zz, xy, yz, zx = (-x / 10 for x in row["stress_kb"])
            row["stress_tensor_gpa_tension_positive"] = [[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]
            row["stress_review"] = "review"
        if fit:
            try:
                if "eos_exclusion" in row:
                    raise ValueError(row["eos_exclusion"])
                signature = []
                for name in ("INCAR", "KPOINTS", "POTCAR"):
                    source = directory / name
                    if not source.resolve().is_relative_to(workdir.resolve()) or not source.is_file():
                        raise ValueError(f"eos_input_required_under_workdir:{name}")
                    with source.open("rb") as stream:
                        signature.append(hashlib.file_digest(stream, "sha256").hexdigest())
                if settings is None:
                    settings = signature
                if signature != settings:
                    raise ValueError("eos_settings_mismatch")
                if (not summary["completed"] or summary["truncated"] or summary["error_markers"]
                        or not re.search(r"general timing and accounting informations|voluntary context switches",
                                         final_cycle, re.I)
                        or not summary["electronic_cycles"]["all_cycles_converged"]
                        or row["energy"] is None or not row["volume"] or row["volume"] <= 0):
                    raise ValueError("incomplete_volume_point")
            except (ValueError, OSError) as exc:
                row["blocker"] = str(exc)
                retry.append(directory.name)
    if fit:
        import numpy as np
        from chem_compute_vasp.modeling.specialized import fit_static_eos

        result = {"rows": rows, "row_count": len(rows), "retry_labels": retry, "status": "needs_attention",
                  "energy_kind": "TOTEN_eV", "volume_unit": "angstrom3", "stress_unit": "kbar"}
        if retry:
            return {**result, "blockers": ["repair_volume_points"]}
        volumes = [r["volume"] for r in rows]
        if len(set(volumes)) != len(rows) or len(rows) < 5:
            return {**result, "blockers": ["five_or_more_distinct_volumes_required"]}
        try:
            fitted = fit_static_eos(volumes, [r["energy"] for r in rows], fit)
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return {**result, "blockers": [str(exc)]}
        residual = fitted["predicted_minus_observed_ev"]
        fitted["largest_residual_label"] = rows[int(np.argmax(np.abs(residual)))]["label"]
        return {**result, "status": "review", "fit": fitted}
    return {
        "status": "ok",
        "workdir": str(workdir),
        "row_count": len(rows),
        "stress_retry_labels": [r["label"] for r in rows if r["stress_review"] != "review"],
        "tensor_review_labels": [r["label"] for r in rows if r.get("elastic_tensor", {}).get("blockers")],
        "fit_input": [
            {"label": row["label"], "volume": row["volume"], "energy": row["energy"]}
            for row in rows
            if "eos_exclusion" not in row and row["volume"] is not None and row["energy"] is not None
        ],
        "rows": rows,
    }


def parse_last_match_float(text: str, pattern: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.I)
    return float(matches[-1]) if matches else None


def parse_stress_kb(text: str) -> list[float] | None:
    for line in reversed(text.splitlines()):
        if "in kB" in line:
            try:
                values = list(map(float, line.split("in kB", 1)[1].split()))
            except ValueError:
                return None
            return values if len(values) == 6 and all(map(math.isfinite, values)) else None
    return None


def parse_floats(text: str) -> list[float]:
    return [
        float(match) for match in re.findall(r"[+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+-]?\d+)?", text)
    ]


def parse_family_output(family: str, workdir: Path, runbook: str | None = None) -> JsonDict:
    from servers.vasp_family_checks import vasp_acceptance_check
    from servers.vasp_incar_profiles import normalize_profile
    from servers.vasp_recovery import vasp_restart_plan

    if family == "neb":
        return parse_neb_result(workdir)
    if family == "dos_band":
        return parse_dos_band_result(workdir)
    if family == "aimd":
        return parse_aimd_result(workdir)
    if family == "phonon":
        return vasp_parse_phonon({"workdir": str(workdir)})
    if family == "elastic_eos":
        return parse_elastic_eos_result(workdir)
    if family == "restart":
        return vasp_restart_plan({"workdir": str(workdir)})
    return vasp_acceptance_check({
        "workdir": str(workdir), "task_type": normalize_profile(family), "runbook": runbook,
    })


def build_postprocess_route(workdir: Path, family: str) -> JsonDict:
    family = normalize_task_family(family)
    matrix = VASP_TASK_FAMILY_MATRIX.get(family, {})
    tools = [str(tool) for tool in matrix.get("postprocess_tools", [])]
    steps = []
    for tool in tools:
        required_files = POSTPROCESS_INPUTS.get(tool, [])
        missing = [name for name in required_files if not _usable_postprocess_input(workdir / name)]
        steps.append(
            {
                "tool": tool,
                "required_inputs": required_files,
                "ready": not missing,
                "missing_inputs": missing,
            }
        )
    return {
        "status": "ok",
        "workdir": str(workdir),
        "task_family": family,
        "required_tools": tools,
        "steps": steps,
    }


def _usable_postprocess_input(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def postprocess_tool_ready(tool: str, files: dict[str, Path]) -> bool:
    return all(name in files and _usable_postprocess_input(files[name]) for name in POSTPROCESS_INPUTS.get(tool, []))
