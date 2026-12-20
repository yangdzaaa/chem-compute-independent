"""Existing VASP output parsing and postprocessing route selection."""

from __future__ import annotations

import hashlib
import math
import re
from itertools import pairwise
from pathlib import Path

from chem_compute_vasp.aimd_trajectory import parse_aimd_result, parse_poscar_counts
from chem_compute_vasp.aimd_trajectory import parse_oszicar_md as parse_oszicar_md
from chem_compute_vasp.aimd_trajectory import parse_xdatcar_steps as parse_xdatcar_steps
from chem_compute_vasp.calculation_analysis import (
    evaluate_outcar_spectrum,
    parse_slow_growth_report,
    read_outcar_spectrum,
)
from chem_compute_vasp.dos import render_vaspkit_pdos_png, vaspkit_projected_dos_sum
from chem_compute_vasp.force_metrics import parse_force_metrics
from chem_compute_vasp.input_validation import last_finite_record_float as last_finite_record_float
from chem_compute_vasp.input_validation import normalize_task_family as normalize_task_family
from chem_compute_vasp.input_validation import parse_toten_energy as parse_toten_energy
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
    from servers.vasp_family_checks import parse_incar
    from servers.vasp_parser_snapshots import vasp_parse_oszicar

    image_dirs = sorted(
        (
            path
            for path in workdir.iterdir()
            if path.is_dir() and re.fullmatch(r"\d{2,}", path.name)
        ),
        key=lambda path: int(path.name),
    )
    neb_dat = workdir / "neb.dat"
    if not neb_dat.exists():
        neb_dat = workdir / "NEB.dat"
    neb_points = parse_neb_dat(neb_dat) if neb_dat.exists() else []
    images = []
    broken_images = []
    image_break_reasons: dict[str, list[str]] = {}
    for image_dir in image_dirs:
        poscar_path = image_dir / "POSCAR"
        atom_count = parse_poscar_atom_count(poscar_path) if poscar_path.exists() else None
        oszicar = (
            vasp_parse_oszicar({"path": str(image_dir / "OSZICAR")})
            if (image_dir / "OSZICAR").exists()
            else None
        )
        outcar_text = (
            read_bounded(image_dir / "OUTCAR", 2_000_000) if (image_dir / "OUTCAR").exists() else ""
        )
        force_metrics = parse_force_metrics(outcar_text) if outcar_text else {}
        max_force = force_metrics.get("max_force_ev_per_ang")
        outcar_summary = (
            vasp_parse_outcar_summary({"path": str(image_dir / "OUTCAR"), "max_bytes": 2_000_000})
            if (image_dir / "OUTCAR").exists()
            else None
        )
        reasons = []
        if not poscar_path.exists():
            reasons.append("missing_poscar")
        if not oszicar:
            reasons.append("missing_oszicar")
        if not (image_dir / "OUTCAR").exists():
            reasons.append("missing_outcar")
        if not oszicar or oszicar.get("last_free_energy") is None:
            reasons.append("missing_energy")
        if max_force is None or not force_metrics.get("latest_force_block_complete"):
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
    energies = [point["energy"] for point in neb_points if point.get("energy") is not None]
    parser_blockers = []
    if len(image_dirs) < 3:
        parser_blockers.append("neb_image_set_incomplete")
    image_ids = [int(path.name) for path in image_dirs]
    if image_ids != list(range(len(image_dirs))):
        parser_blockers.append("neb_image_sequence_incomplete")
    try:
        incar_images = parse_incar(workdir / "INCAR").get("IMAGES", "")
    except OSError:
        incar_images = ""
    if not re.fullmatch(r"\d{1,6}", incar_images) or int(incar_images) < 1:
        expected_image_count = None
    else:
        expected_image_count = int(incar_images) + 2
    if expected_image_count != len(image_dirs):
        parser_blockers.append("neb_image_count_mismatch")
    if len(energies) != len(image_dirs) or len(energies) < 3:
        parser_blockers.append("neb_energy_profile_incomplete")
        barrier = None
    elif neb_points[0]["reaction_coordinate"] != 0.0 or any(
        current["reaction_coordinate"] <= previous["reaction_coordinate"]
        for previous, current in pairwise(neb_points)
    ):
        parser_blockers.append("neb_reaction_coordinate_invalid")
        barrier = None
    elif expected_image_count != len(image_dirs) or image_ids != list(range(len(image_dirs))):
        barrier = None
    else:
        barrier = max(energies) - energies[0]
    if broken_images:
        parser_blockers.append("neb_image_outputs_incomplete")
    return {
        "status": "ok" if not parser_blockers else "partial",
        "workdir": str(workdir),
        "image_count": len(image_dirs),
        "images": images,
        "neb_dat": {"path": str(neb_dat), "exists": neb_dat.exists(), "points": neb_points},
        "barrier": barrier,
        "broken_images": broken_images,
        "image_break_reasons": image_break_reasons,
        "parser_blockers": parser_blockers,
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
    if len(lines) < 7 or any(not line for line in lines[:7]):
        return None
    scale_fields = lines[1].split()
    if len(scale_fields) not in {1, 3}:
        return None
    try:
        scale = [float(value) for value in scale_fields]
        lattice = [[float(value) for value in line.split()[:3]] for line in lines[2:5]]
    except ValueError:
        return None
    if any(not math.isfinite(value) or value == 0 for value in scale) or any(
        len(row) != 3 or not all(math.isfinite(value) for value in row) for row in lattice
    ):
        return None
    counts = parse_poscar_counts(lines[5])
    count_index = 5
    if counts is None:
        counts = parse_poscar_counts(lines[6])
        count_index = 6
    if counts is None:
        return None

    coordinate_index = count_index + 1
    if coordinate_index >= len(lines):
        return None
    if lines[coordinate_index].strip().lower().startswith("s"):
        coordinate_index += 1
    if coordinate_index >= len(lines):
        return None
    mode_fields = lines[coordinate_index].strip().lower().split()
    if not mode_fields or mode_fields[0] not in {"d", "direct", "c", "cartesian", "k"}:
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
    return atom_count


def parse_neb_dat(path: Path) -> list[JsonDict]:
    points = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        values = parse_floats(line)
        if len(values) >= 2 and math.isfinite(values[0]) and math.isfinite(values[1]):
            points.append(
                {"reaction_coordinate": values[0], "energy": values[1], "raw": line.strip()}
            )
    return points


def parse_max_force(text: str) -> float | None:
    return parse_force_metrics(text)["max_force_ev_per_ang"]


def parse_dos_band_result(workdir: Path, *, occupancy_cutoff: float | None = None) -> JsonDict:
    doscar = parse_doscar(workdir / "DOSCAR") if (workdir / "DOSCAR").exists() else None
    eigenval = None
    if (workdir / "EIGENVAL").is_file():
        eigenval = parse_eigenval(workdir / "EIGENVAL", occupancy_cutoff=occupancy_cutoff)
    procar_path = workdir / "PROCAR"
    procar = parse_procar_summary(procar_path) if procar_path.exists() else None
    band_center_path = workdir / "BAND_CENTER"
    band_center = None
    if band_center_path.is_file():
        try:
            band_center = parse_vaspkit_band_centers(band_center_path)
        except OSError as exc:
            band_center = {
                "status": "unavailable",
                "source": str(band_center_path),
                "reason": str(exc),
            }
    return {
        "status": "ok",
        "workdir": str(workdir),
        "fermi_energy": doscar.get("fermi_energy") if doscar else None,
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
            if eigenval and occupancy_cutoff is not None
            else {}
        ),
        **({"band_centers": band_center} if band_center is not None else {}),
        "spin_channels": eigenval.get("spin_channels") if eigenval else None,
        "vbm": eigenval.get("vbm") if eigenval else None,
        "cbm": eigenval.get("cbm") if eigenval else None,
        "kpoint_count": eigenval.get("kpoint_count") if eigenval else None,
        "band_count": eigenval.get("band_count") if eigenval else None,
        "procar_present": procar_path.exists() and procar_path.stat().st_size > 0,
        "procar_summary": procar,
        "sources": {
            "DOSCAR": str(workdir / "DOSCAR") if (workdir / "DOSCAR").exists() else None,
            "EIGENVAL": str(workdir / "EIGENVAL") if (workdir / "EIGENVAL").exists() else None,
            "PROCAR": str(procar_path) if procar_path.exists() else None,
        },
    }


def vasp_parse_dos_band(arguments: JsonDict) -> JsonDict:
    from servers.vasp_input_compiler import _publish_vasp_compiled_inputs

    workdir = Path(arguments["workdir"]).resolve()
    try:
        result = parse_dos_band_result(workdir, occupancy_cutoff=arguments.get("occupancy_cutoff"))
    except ValueError as exc:
        return {"status": "unavailable", "reason": str(exc)}
    if selection := arguments.get("projected_dos"):
        try:
            paths = [(workdir / selection["file"]).resolve()]
            if name := selection.get("spin_down_file"):
                paths.append((workdir / name).resolve())
            if len(set(paths)) != len(paths) or any(
                not path.is_relative_to(workdir) or not path.is_file() for path in paths
            ):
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
            result["projected_dos"] = projection
        except (ImportError, OSError, ValueError, KeyError) as exc:
            result["projected_dos"] = {"status": "unavailable", "reason": str(exc)}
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


def parse_doscar(path: Path) -> JsonDict:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    header_values = parse_floats(lines[5]) if len(lines) > 5 else []
    point_count = int(header_values[2]) if len(header_values) >= 3 else max(0, len(lines) - 6)
    fermi_energy = header_values[3] if len(header_values) >= 4 else None
    numeric_points = [parse_floats(line) for line in lines[6:] if len(parse_floats(line)) >= 2]
    return {
        "path": str(path),
        "point_count": min(point_count, len(numeric_points))
        if point_count
        else len(numeric_points),
        "fermi_energy": fermi_energy,
    }


def parse_eigenval(path: Path, *, occupancy_cutoff: float | None = None, contents: bytes | None = None) -> JsonDict:
    lines = (path.read_bytes() if contents is None else contents).decode("utf-8", errors="replace").splitlines()
    counts = parse_floats(lines[5]) if len(lines) > 5 else []
    electron_count = int(counts[0]) if len(counts) >= 3 else None
    kpoint_count = int(counts[1]) if len(counts) >= 3 else None
    band_count = int(counts[2]) if len(counts) >= 3 else None
    band_rows: list[list[float]] = []
    row_kpoints: list[list[float] | None] = []
    valid_kpoint_headers = 0
    if kpoint_count and band_count:
        cursor = 6
        for _ in range(kpoint_count):
            kpoint = None
            while cursor < len(lines) and not parse_floats(lines[cursor]):
                cursor += 1
            if cursor < len(lines):
                coordinates = parse_floats(lines[cursor])
                if len(coordinates) == 4 and all(map(math.isfinite, coordinates)):
                    valid_kpoint_headers += 1
                    kpoint = coordinates[:3]
            cursor += 1
            for _ in range(band_count):
                if cursor >= len(lines):
                    break
                values = parse_floats(lines[cursor])
                cursor += 1
                if len(values) >= 3:
                    band_rows.append(values)
                    row_kpoints.append(kpoint)
    else:
        band_rows = [values for line in lines[6:] if len(values := parse_floats(line)) >= 3]
    spin_channels = 2 if any(len(values) >= 5 for values in band_rows) else 1
    if occupancy_cutoff is not None and (
        not math.isfinite(occupancy_cutoff) or not 0 <= occupancy_cutoff <= 2 / spin_channels
    ):
        raise ValueError("occupancy_cutoff_exceeds_spin_channel_capacity")
    band_table_complete = bool(
        kpoint_count
        and band_count
        and valid_kpoint_headers == kpoint_count
        and len(band_rows) == kpoint_count * band_count
        and all(
            len(values) == (5 if spin_channels == 2 else 3)
            and values[0] == index % band_count + 1
            and all(map(math.isfinite, values))
            for index, values in enumerate(band_rows)
        )
    )
    channels = ["up", "down"] if spin_channels == 2 else ["total"]
    occupied_by_spin: dict[str, list[float]] = {channel: [] for channel in channels}
    unoccupied_by_spin: dict[str, list[float]] = {channel: [] for channel in channels}
    occupied_kpoints: dict[str, list[list[float]]] = {channel: [] for channel in channels}
    empty_kpoints: dict[str, list[list[float]]] = {channel: [] for channel in channels}
    occupied_edges = dict.fromkeys(channels, -math.inf)
    empty_edges = dict.fromkeys(channels, math.inf)
    for index, values in enumerate(band_rows):
        if spin_channels == 2 and len(values) >= 5:
            row = {"up": (values[1], values[3]), "down": (values[2], values[4])}
        elif spin_channels == 1:
            row = {"total": (values[1], values[2])}
        else:
            continue
        for channel, (energy, occupancy) in row.items():
            occupied = (
                occupancy >= occupancy_cutoff
                if occupancy_cutoff
                else occupancy > (0.5 if occupancy_cutoff is None else 0.0)
            )
            if occupied:
                occupied_by_spin[channel].append(energy)
            else:
                unoccupied_by_spin[channel].append(energy)
            if occupancy_cutoff is not None and band_table_complete:
                kpoint = row_kpoints[index]
                assert kpoint is not None
                edges, locations = (
                    (occupied_edges, occupied_kpoints) if occupied else (empty_edges, empty_kpoints)
                )
                if energy > edges[channel] if occupied else energy < edges[channel]:
                    edges[channel] = energy
                    locations[channel] = [kpoint]
                elif energy == edges[channel] and kpoint not in locations[channel]:
                    locations[channel].append(kpoint)
    spin_edges = {
        channel: {
            "vbm": max(occupied) if occupied else None,
            "cbm": min(unoccupied) if unoccupied else None,
        }
        for channel in channels
        for occupied, unoccupied in [(occupied_by_spin[channel], unoccupied_by_spin[channel])]
    }
    spin_band_gaps = {
        channel: edges["cbm"] - edges["vbm"]
        for channel, edges in spin_edges.items()
        if edges["vbm"] is not None and edges["cbm"] is not None
    }
    occupied_all = [energy for values in occupied_by_spin.values() for energy in values]
    unoccupied_all = [energy for values in unoccupied_by_spin.values() for energy in values]
    vbm = max(occupied_all) if occupied_all else None
    cbm = min(unoccupied_all) if unoccupied_all else None
    fundamental_band_gap = cbm - vbm if vbm is not None and cbm is not None else None
    band_gap = min(spin_band_gaps.values()) if spin_band_gaps else fundamental_band_gap
    if occupancy_cutoff is not None and not band_table_complete:
        band_gap = fundamental_band_gap = vbm = cbm = None
        spin_edges = {}
        spin_band_gaps = {}
    return {
        "path": str(path),
        "electron_count": electron_count,
        "kpoint_count": kpoint_count,
        "band_count": band_count,
        "vbm": vbm,
        "cbm": cbm,
        "band_gap": band_gap,
        "fundamental_band_gap": fundamental_band_gap,
        "spin_channels": spin_channels,
        "spin_edges": spin_edges,
        "spin_band_gaps": spin_band_gaps,
        "occupancy_cutoff": 0.5 if occupancy_cutoff is None else occupancy_cutoff,
        "occupancy_comparison": ">=" if occupancy_cutoff else ">",
        "band_table_complete": band_table_complete,
        "observed_band_rows": len(band_rows),
        "band_edge_kpoints": {
            channel: {
                "vbm_fractional": occupied_kpoints[channel],
                "cbm_fractional": empty_kpoints[channel],
            }
            for channel in channels
        }
        if occupancy_cutoff is not None and band_table_complete
        else None,
    }


def parse_procar_summary(path: Path) -> JsonDict:
    text = read_bounded(path, 2_000_000)
    header = re.search(
        r"#\s*of\s*k-points:\s*(\d+).*?#\s*of\s*bands:\s*(\d+).*?#\s*of\s*ions:\s*(\d+)",
        text,
        flags=re.I | re.S,
    )
    projection_rows = [
        line
        for line in text.splitlines()
        if line.strip().lower().startswith("tot") and len(parse_floats(line)) >= 2
    ]
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "kpoint_count": int(header.group(1)) if header else None,
        "band_count": int(header.group(2)) if header else None,
        "ion_count": int(header.group(3)) if header else None,
        "has_projection_weights": bool(projection_rows),
        "projection_row_count": len(projection_rows),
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


def _mesh_thermal(path: Path, temperatures: list[float], options: JsonDict) -> JsonDict:
    import numpy as np
    import yaml
    from phonopy.phonon.thermal_properties import mode_cv, mode_F, mode_S, mode_ZPE
    from phonopy.physical_units import get_physical_units

    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if options.get("mesh_source_sha256", digest).lower() != digest:
        raise ValueError("phonopy_mesh_source_digest_mismatch")
    try:
        mesh = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ValueError("invalid_mesh_yaml") from exc
    if not isinstance(mesh, dict) or mesh.get("frequency_unit", "THz") != "THz":
        raise ValueError("mesh_requires_thz")
    points, grid, atoms = mesh["phonon"], mesh["mesh"], mesh["natom"]
    if (len(grid) != 3 or any(type(n) is not int or n < 1 for n in grid)
            or len(points) != mesh["nqpoint"] or type(atoms) is not int or atoms < 1):
        raise ValueError("invalid_mesh_dimensions")
    weights, bands, positions = [], [], set()
    for point in points:
        q = tuple(round(float(x) % 1, 10) % 1 for x in point["q-position"])
        weight = point["weight"]
        modes = [float(b["frequency"]) for b in point["band"]]
        if (len(q) != 3 or not all(map(math.isfinite, q)) or q in positions
                or type(weight) is not int or weight < 1 or len(modes) != 3 * atoms
                or not all(map(math.isfinite, modes))):
            raise ValueError("invalid_q_point_or_mode_coverage")
        if modes.count(0) > (3 if not any(q) else 0):
            raise ValueError("unresolved_zero_modes")
        positions.add(q)
        weights.append(weight)
        bands.append(modes)
    if sum(weights) != math.prod(grid):
        raise ValueError("mesh_weight_sum_mismatch")
    frequencies = np.asarray(bands)
    result = dict(mesh=grid, source_sha256=digest, maximum_thz=float(frequencies.max()),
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
                    weights = np.square(vector).sum(axis=(1,2))
                    if not 0 < weights.sum() < math.inf:
                        raise ValueError("invalid_complex_mode_norm")
                    row.update(status="normalized_squared_eigenvector", atom_weights=(weights/weights.sum()).tolist())
                projections.append(row)
        result["imaginary_projections"] = projections
        return dict(result, status="blocked", blockers=["imaginary_modes_on_mesh"])
    positive = frequencies > 0
    threshold = options.get("soft_mode_threshold_thz", 0)
    result.update(frequency_unit="THz", soft_mode_threshold_thz=threshold,
                  energy_unit="eV/primitive_cell", phase_stability_verified=False)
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
    rows = []
    for t in temperatures:
        if not 0 <= t < math.inf:
            raise ValueError("invalid_temperature")
        free, entropy, cv = zpe, 0.0, 0.0
        if t:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                free, entropy, cv = (float(factors @ fn(t, energies)) for fn in (mode_F, mode_S, mode_cv))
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
            direct = float(factors @ mode_F(t, energies)) if t else zpe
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


def vasp_parse_phonon(arguments: JsonDict) -> JsonDict:
    from servers.vasp_compute_audit import find_frequency_outcar, observe_frequency_outcar

    workdir = Path(arguments["workdir"]).resolve()
    if spec := arguments.get("qha"):
        if arguments.keys() - {"workdir", "qha"}:
            raise ValueError("qha_requires_separate_call")
        try:
            from chem_compute_vasp.modeling.phonon_qha import solve_qha

            return solve_qha(spec, workdir=workdir)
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
                _review_transport_harmonic_mesh(workdir, transport, check)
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
            if "temperature_k" not in arguments:
                return result
            raise ValueError("frequency_outcar_missing")
        summary = {}
        try:
            if "temperature_k" in arguments:
                spectrum = read_outcar_spectrum(outcar, summary_out=summary)
        finally:
            observation = observe_frequency_outcar(outcar, summary=summary or None)
            result["outcar_frequency_summary"] = observation
            if not result["frequency_count"] and observation["observed_mode_count"]:
                from chem_compute_vasp.text_output import _THZ_TO_CM1

                result.update(
                    frequency_source=outcar.name,
                    frequency_count=observation["observed_mode_count"],
                    imaginary_mode_count=observation["imaginary_mode_count"],
                    min_frequency=observation["min_frequency_cm1"] / _THZ_TO_CM1,
                    imaginary_modes=[value / _THZ_TO_CM1 for value in observation["imaginary_modes_cm1"]],
                    spectrum_review=observation["observation"],
                )
        if "temperature_k" not in arguments:
            return result
        result["harmonic_thermochemistry"] = evaluate_outcar_spectrum(
            spectrum,
            temperature=arguments["temperature_k"],
            expected_mode_count=arguments["expected_mode_count"],
            transition_state=arguments.get("transition_state", False),
        )
    except (ImportError, KeyError, OSError, ValueError) as exc:
        key = (
            "harmonic_thermochemistry"
            if "temperature_k" in arguments
            else "outcar_frequency_summary"
        )
        result[key] = {"status": "unavailable", "reason": str(exc)}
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
    phonopy_yaml = workdir / "phonopy.yaml"
    if not phonopy_yaml.exists():
        phonopy_yaml = workdir / "band.yaml"
    frequencies = parse_phonopy_frequencies(phonopy_yaml) if phonopy_yaml.exists() else []
    if not frequencies and (workdir / "band.yaml").is_file():
        phonopy_yaml = workdir / "band.yaml"
        frequencies = parse_phonopy_frequencies(phonopy_yaml)
    imaginary = [value for value in frequencies if value < -1e-6]
    return {
        "status": "ok",
        "workdir": str(workdir),
        "force_constants_present": force_constants.exists() and force_constants.stat().st_size > 0,
        "phonopy_yaml": str(phonopy_yaml) if phonopy_yaml.exists() else None,
        "frequency_count": len(frequencies),
        "frequency_source": phonopy_yaml.name if frequencies else None,
        "frequency_unit": "THz",
        "spectrum_review": "missing" if not frequencies else (
            "imaginary_modes_observed" if imaginary else "no_imaginary_modes_observed"
        ),
        "imaginary_mode_count": len(imaginary),
        "min_frequency": min(frequencies) if frequencies else None,
        "imaginary_modes": imaginary[:20],
    }


def parse_phonopy_frequencies(path: Path) -> list[float]:
    frequencies = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.search(r"frequency:\s*([+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+-]?\d+)?)", line)
        if match:
            frequencies.append(float(match.group(1)))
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


def parse_elastic_eos_result(workdir: Path, *, fit: str | None = None) -> JsonDict:
    from chem_compute_vasp.text_output import stream_outcar_summary

    from servers.vasp_campaign_snapshot import read_campaign_outcar_tail

    candidate_dirs = [workdir, *[path for path in workdir.iterdir() if path.is_dir()]]
    rows = []
    retry = []
    settings = None
    for directory in sorted(candidate_dirs, key=lambda path: str(path)):
        outcar = directory / "OUTCAR"
        if not outcar.exists():
            if fit and directory != workdir and (directory / "POSCAR").exists():
                retry.append(directory.name)
            continue
        text = read_campaign_outcar_tail(outcar, 2_000_000)
        final_cycle = re.split(r"(?im)^\s*vasp\.\d|Iteration\s+\d+\(\s*1\)", text)[-1]
        rows.append(
            {
                "label": directory.name,
                "path": str(outcar),
                "volume": last_finite_record_float(text, r"volume[ \t]+of[ \t]+cell[ \t]*:"),
                "energy": parse_toten_energy(text),
                "stress_kb": parse_stress_kb(final_cycle),
            }
        )
        summary = stream_outcar_summary(outcar)
        row = rows[-1]
        row["outcar_sha256"] = summary["source_sha256"]
        row["stress_review"] = "unavailable"
        if tensor := _elastic_tensor(final_cycle, summary):
            row["elastic_tensor"] = tensor
        if (row["stress_kb"] and summary["completed"] and not summary["truncated"]
                and re.search(r"general timing and accounting informations|voluntary context switches", final_cycle, re.I)
                and not summary["error_markers"] and summary["electronic_cycles"]["all_cycles_converged"]):
            xx, yy, zz, xy, yz, zx = (-x / 10 for x in row["stress_kb"])
            row["stress_tensor_gpa_tension_positive"] = [[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]]
            row["stress_review"] = "review"
        if fit:
            try:
                signature = [hashlib.sha256((directory / name).read_bytes()).hexdigest()
                             for name in ("INCAR", "KPOINTS", "POTCAR")]
                if settings is None:
                    settings = signature
                if signature != settings:
                    raise ValueError("eos_settings_mismatch")
                if (not summary["completed"] or summary["truncated"] or summary["error_markers"]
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
            if row["volume"] is not None and row["energy"] is not None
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


def parse_family_output(family: str, workdir: Path) -> JsonDict:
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
        return parse_phonon_result(workdir)
    if family == "elastic_eos":
        return parse_elastic_eos_result(workdir)
    if family == "restart":
        return vasp_restart_plan({"workdir": str(workdir)})
    return vasp_acceptance_check({"workdir": str(workdir), "task_type": normalize_profile(family)})


def build_postprocess_route(workdir: Path, family: str) -> JsonDict:
    family = normalize_task_family(family)
    matrix = VASP_TASK_FAMILY_MATRIX.get(family, {})
    tools = [str(tool) for tool in matrix.get("postprocess_tools", [])]
    steps = []
    for tool in tools:
        required_files = POSTPROCESS_INPUTS.get(tool, [])
        steps.append(
            {
                "tool": tool,
                "required_inputs": required_files,
                "ready": postprocess_tool_ready(
                    tool,
                    {path.name: path for path in workdir.iterdir()} if workdir.exists() else {},
                ),
                "missing_inputs": [
                    name for name in required_files if not (workdir / name).exists()
                ],
            }
        )
    return {
        "status": "ok",
        "workdir": str(workdir),
        "task_family": family,
        "required_tools": tools,
        "steps": steps,
    }


def postprocess_tool_ready(tool: str, files: dict[str, Path]) -> bool:
    required = POSTPROCESS_INPUTS.get(tool, [])
    if not required:
        return True
    return any(name in files for name in required)
