"""Existing SOC, magnetism and charge postprocessing preparation."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from chem_compute_vasp.calculation_analysis import (
    collect_outcar_method,
    incar_values,
    review_outcar_method,
)
from chem_compute_vasp.charge_difference import (
    charge_difference_fragment_inputs,
    charge_difference_fragment_plan,
    charge_difference_nbands_review,
    planar_charge_difference,
)
from chem_compute_vasp.incar_annotations import render_annotated_incar
from chem_compute_vasp.input_validation import int_or_none as int_or_none
from chem_compute_vasp.input_validation import (
    parse_potcar_metadata_bytes as parse_potcar_metadata_bytes,
)
from chem_compute_vasp.magnetic_seeds import compare_spin_seeds
from chem_compute_vasp.modeling.electrochemistry import (
    fixed_charge_work_function_series,
    slab_work_function,
)
from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint
from chem_mcp_shared import JsonDict


def _axis(value: str) -> tuple[float, ...]:
    vector = tuple(map(float, value.split()))
    length = math.hypot(*vector)
    if len(vector) != 3 or not 0 < length < math.inf:
        raise ValueError("invalid_saxis")
    return tuple(x / length for x in vector)


def _compare_soc(root: Path, labels: list[str], axes: JsonDict | None = None) -> JsonDict:
    from chem_compute_vasp.magnetic_observation import soc_energy_resolution
    from chem_compute_vasp.terminal_energy import local_comparison_records
    from chem_compute_vasp.text_output import stream_outcar_summary

    from servers.vasp_output_routes import truthy

    if axes is not None:
        from servers.vasp_family_checks import vasp_task_family_check

        return vasp_task_family_check({
            "workdir": str(root), "task_family": "soc_magnetism", "series_directories": labels,
            "compare_magnetic_axes": axes,
        })

    rows = []
    retry = []
    settings = None
    axes = []
    for label in labels:
        row = {"label": label}
        rows.append(row)
        try:
            directory = (root / label).resolve()
            if not directory.is_relative_to(root):
                raise ValueError("soc_directory_outside_workdir")
            tags = incar_values((directory / "INCAR").read_text())
            axis = _axis(tags.pop("SAXIS", ""))
            if not truthy(tags.get("LSORBIT")) or int(tags.get("NSW", "0")) != 0:
                raise ValueError("static_soc_required")
            signature = (tags, *(hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                 for name in ("POSCAR", "KPOINTS", "POTCAR")))
            outcar = directory / "OUTCAR"
            actual: dict[str, str] = {}
            summary = stream_outcar_summary(
                outcar, observe=lambda block, settings=actual: collect_outcar_method(block.splitlines(), settings)
            )
            row.update(axis=axis, outcar_sha256=summary["source_sha256"])
            if not summary.get("source_unchanged") or summary.get("run_header_count", 0) > 1:
                raise ValueError("soc_output_changed_or_restarted")
            if (not summary["completed"] or summary["truncated"] or summary["error_markers"]
                    or not summary["electronic_cycles"]["all_cycles_converged"]
                    or summary["total_energy_ev"] is None):
                raise ValueError("incomplete_soc_output")
            review, _ = local_comparison_records(directory, summary)
            row["terminal_energy_review"] = review
            if review["blockers"]:
                raise ValueError(review["blockers"][0])
            observed = _axis(" ".join(actual.pop("SAXIS", "").split()[:3]))
            audit = {"details": {}, "blockers": [], "warnings": []}
            review_outcar_method(actual, tags, audit)
            if audit["blockers"]:
                raise ValueError(audit["blockers"][0])
            echo = audit["details"]["effective_settings"]
            row.update(method_readback=echo, warnings=audit["warnings"])
            signature = (*signature, echo)
            if ((actual.get("NSW") is not None and float(actual["NSW"]) != 0)
                    or ("LNONCOLLINEAR" in actual and not truthy(actual["LNONCOLLINEAR"]))):
                raise ValueError("mae_executed_static_spinor_required:" + label)
            if not truthy(actual.get("LSORBIT", "")) or math.dist(axis, observed) > 1e-5:
                raise ValueError("soc_axis_readback_mismatch")
            if settings is not None and signature != settings:
                raise ValueError("soc_inputs_differ_beyond_saxis")
            if any(sum(a * b for a, b in zip(axis, other, strict=True)) > 1 - 1e-8 for other in axes):
                raise ValueError("duplicate_saxis")
            settings = signature
            axes.append(axis)
            row["toten_ev"] = summary["total_energy_ev"]
            row["toten_print_resolution_ev"] = summary["toten_print_resolution_ev"]
        except (OSError, ValueError, IndexError) as exc:
            row["blocker"] = str(exc)
            retry.append(label)
    if not retry:
        minimum = min(r["toten_ev"] for r in rows)
        for row in rows:
            row["relative_mev_per_cell"] = 1000 * (row["toten_ev"] - minimum)
    precision = soc_energy_resolution(
        {row["label"]: row["toten_ev"] for row in rows},
        {row["label"]: row["toten_print_resolution_ev"] for row in rows},
    ) if not retry else {}
    return {"status": "needs_attention" if retry else "review", "rows": rows,
            "axis_spread_mev_per_cell": None if retry else max(r["relative_mev_per_cell"] for r in rows),
            "retry_labels": retry, "final_moment_direction_verified": False, **precision}


def vasp_soc_magnetism_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_family_checks import vasp_family_result

    workdir = Path(arguments["workdir"]).resolve()
    if labels := arguments.get("anisotropy_directories"):
        if arguments.get("spin_comparison") or arguments.get("include_site_moments"):
            return {"status": "BLOCK", "blockers": ["choose_one_magnetic_operation"]}
        return _compare_soc(workdir, labels, arguments.get("compare_magnetic_axes"))
    if "compare_magnetic_axes" in arguments:
        return {"status": "BLOCK", "blockers": ["magnetic_axes_require_anisotropy_directories"]}
    if comparison := arguments.get("spin_comparison"):
        if arguments.get("include_site_moments"):
            return {"status": "BLOCK", "blockers": ["choose_one_magnetic_operation"]}
        if "project_binding" in comparison:
            from servers.vasp_spin_binding import compare_project_spin_seeds

            return compare_project_spin_seeds(arguments)
        directories = [workdir, *(Path(p).resolve() for p in comparison["other_workdirs"])]
        if len(set(directories)) != len(directories):
            return {"status": "not_evaluated", "blockers": ["duplicate_spin_directory"], "runs": [],
                    "wavefunction_stability": "not_evaluated"}
        return compare_spin_seeds(
            directories,
            comparison["fragment_indices_1based"],
            comparison["near_degeneracy_ev"],
        )
    return vasp_family_result(workdir, "soc_magnetism", "acceptance",
                              options={"include_site_moments": arguments.get("include_site_moments") is True})


def _distinct_files(paths: list[Path]) -> bool:
    """A different filename may be a hard link to the same calculation."""
    return len({(info.st_dev, info.st_ino) for info in map(Path.stat, paths)}) == len(paths)


def vasp_charge_post_check(arguments: JsonDict) -> JsonDict:
    from servers.vasp_family_checks import vasp_family_result

    workdir = Path(str(arguments["workdir"])).resolve()
    sources = arguments.get("charge_difference")
    preparation = arguments.get("prepare_fragments")
    operations = (
        "fixed_charge_series",
        "work_function",
        "prepare_elf",
        "prepare_lobster_reference",
        "inspect_elf",
        "prepare_fragments",
        "charge_difference",
    )
    if sum(bool(arguments.get(key)) for key in operations) > 1:
        return {"status": "BLOCK", "blockers": ["choose_one_charge_post_operation"]}
    if spec := arguments.get("work_function"):
        try:
            paths = [(workdir / spec.get(key, key.upper())).resolve() for key in ("outcar", "locpot")]
            if any(not path.is_relative_to(workdir) or not path.is_file() for path in paths) or not _distinct_files(paths):
                raise ValueError("distinct_outcar_locpot_required_under_workdir")
            return slab_work_function(paths[0], paths[1], spec)
        except (ImportError, OSError, ValueError, KeyError, IndexError, ArithmeticError) as exc:
            return {"status": "BLOCK", "blockers": ["slab_work_function_failed"], "reason": str(exc)}
    if series := arguments.get("fixed_charge_series"):
        try:
            points = [
                (
                    point["charge_e"],
                    (workdir / point["outcar"]).resolve(),
                    (workdir / point["locpot"]).resolve() if point.get("locpot") else None,
                )
                for point in series["points"]
            ]
            if any(
                path is not None and (not path.is_relative_to(workdir) or not path.is_file())
                for _, outcar, locpot in points
                for path in (outcar, locpot)
            ) or not _distinct_files([outcar for _, outcar, _ in points]):
                raise ValueError("distinct_charge_series_outcars_required_under_workdir")
            if len({charge for charge, _, _ in points}) != len(points):
                raise ValueError("distinct_charge_series_charges_required")
            return fixed_charge_work_function_series(
                points,
                vacuum_side=series["vacuum_side"],
                reference_ev=series["reference_energy_ev"],
                locpot_windows=series.get("locpot_windows"),
                locpot_component=series.get("locpot_component", "scalar"),
                max_range_ev=series.get("max_range_ev"),
                target_potential_v=series.get("target_potential_v"),
                curve=series if "target_potentials_v" in series else None,
                reference_options=series if "target_potentials_v" not in series and (
                    "electrode" in series or "reference_energy_scale" in series or "reference_ref" in series
                ) else None,
            )
        except (ImportError, OSError, ValueError, KeyError) as exc:
            return {
                "status": "BLOCK",
                "blockers": ["fixed_charge_series_analysis_failed"],
                "reason": str(exc),
            }
    elf = arguments.get("prepare_elf")
    lobster = arguments.get("prepare_lobster_reference")
    if elf or lobster:
        try:
            return prepare_charge_post_inputs(workdir, elf or lobster, lobster=bool(lobster))
        except (OSError, ValueError, KeyError) as exc:
            return {
                "status": "BLOCK",
                "blockers": ["charge_post_input_preparation_failed"],
                "reason": str(exc),
            }
    if preparation is not None:
        if sources is not None:
            return {"status": "BLOCK", "blockers": ["choose_fragment_preparation_or_analysis"]}
        try:
            return _prepare_charge_difference_fragments(workdir, preparation)
        except (ImportError, OSError, ValueError, IndexError, KeyError) as exc:
            return {
                "status": "BLOCK",
                "blockers": ["charge_fragment_preparation_failed"],
                "reason": str(exc),
            }
    if sources is None:
        result = vasp_family_result(workdir, "charge_post", "acceptance")
        if arguments.get("inspect_elf"):
            try:
                result["elf"] = inspect_elf_grid(workdir)
            except (ImportError, OSError, ValueError, IndexError) as exc:
                result["elf"] = {"status": "unavailable", "reason": str(exc)}
                result["status"] = "needs_attention"
                result["blockers"].append("elf_grid_unavailable")
        return result
    paths = [(workdir / sources[role]).resolve() for role in ("system", "slab", "adsorbate")]
    if any(not path.is_relative_to(workdir) or not path.is_file() for path in paths):
        return {"status": "BLOCK", "blockers": ["charge_grid_files_required_under_workdir"]}
    try:
        if not _distinct_files(paths):
            return {"status": "BLOCK", "blockers": ["distinct_charge_grid_files_required"]}
        if sources.get("verify_reference_inputs"):
            verify_charge_difference_incars(workdir, paths)
        output = None
        if name := sources.get("volume_output"):
            path = workdir / name
            output = path.parent.resolve() / path.name
            if (
                not output.is_relative_to(workdir)
                or output == workdir
                or not output.parent.is_dir()
            ):
                raise ValueError("volume_output_requires_existing_parent_under_workdir")
            if output.exists() or output.is_symlink():
                raise FileExistsError("charge_difference_volume_output_exists")
        result = planar_charge_difference(*paths, volume_output=output, axis=sources.get("axis", "c"))
        if output and output.name in {"CHGDIFF", "CHGDIFF.gz"}:
            result["field_source"] = {
                "id": "chgdiff-" + result["total_density_sha256"][:12],
                "path": str(output.relative_to(workdir)), "source_sha256": result["total_density_sha256"],
            }
        return result
    except ImportError:
        return {"status": "BLOCK", "blockers": ["pymatgen_charge_parser_unavailable"]}
    except (OSError, ValueError, IndexError, KeyError) as exc:
        return {"status": "BLOCK", "blockers": ["charge_grid_analysis_failed"], "reason": str(exc)}


def inspect_elf_grid(workdir: Path) -> JsonDict:
    import numpy as np
    from pymatgen.io.vasp.outputs import Elfcar

    path = workdir / "ELFCAR"
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError("elfcar_required_under_workdir")
    elf = Elfcar.from_file(path)
    channels = {}
    for key, values in elf.data.items():
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"elf_grid_empty_or_nonfinite:{key}")
        channels[key] = {"minimum": float(values.min()), "maximum": float(values.max())}
    return {
        "status": "observed",
        "source": str(path),
        "grid_shape": list(elf.dim),
        "channels": channels,
        "atom_count": len(elf.structure),
    }


def prepare_charge_post_inputs(workdir: Path, settings: JsonDict, *, lobster: bool) -> JsonDict:
    from servers.vasp_output_routes import truthy

    source = (workdir / settings["structure"]).resolve()
    path = workdir / settings["output_directory"]
    destination = path.parent.resolve() / path.name
    if (
        not source.is_relative_to(workdir)
        or not destination.is_relative_to(workdir)
        or destination == workdir
    ):
        raise ValueError("charge_post_source_and_destination_required_under_workdir")
    paths = {name: (workdir / name).resolve() for name in ("INCAR", "KPOINTS", "POTCAR")}
    if any(not path.is_relative_to(workdir) or not path.is_file() for path in paths.values()):
        raise ValueError("charge_post_reference_inputs_required_under_workdir")
    files = {name: path.read_bytes() for name, path in paths.items()}
    files["POSCAR"] = source.read_bytes()
    fingerprint = parse_neb_structure_fingerprint(files["POSCAR"].decode(), source_file="POSCAR")
    if fingerprint is None or not all(files.values()):
        raise ValueError("charge_post_inputs_or_structure_invalid")
    potcar = parse_potcar_metadata_bytes(files["POTCAR"])
    if potcar["symbols"] != list(fingerprint.species) or potcar["dataset_end_count"] != len(
        fingerprint.species
    ):
        raise ValueError("charge_post_potcar_order_mismatch")
    incar = incar_values(files["INCAR"].decode())
    if (
        int_or_none(incar.get("IMAGES"))
        or truthy(incar.get("LNONCOLLINEAR"))
        or truthy(incar.get("LSORBIT"))
    ):
        raise ValueError("charge_post_preparation_requires_collinear_single_structure_reference")
    incar.update(IBRION="-1", NSW="0", ISTART="0", ICHARG="2", LCHARG=".TRUE.")
    if lobster:
        lobsterin = (workdir / settings["lobsterin"]).resolve()
        if (
            not lobsterin.is_relative_to(workdir)
            or not lobsterin.is_file()
            or not lobsterin.stat().st_size
        ):
            raise ValueError("reviewed_lobsterin_required_under_workdir")
        incar.update(NBANDS=str(settings["nbands"]), ISYM="-1", LWAVE=".TRUE.")
        files["lobsterin"] = lobsterin.read_bytes()
    else:
        incar["LELF"] = ".TRUE."
    files["INCAR"] = render_annotated_incar(
        incar, task_family="charge_post", source="inherited"
    ).encode()
    publish_new_vasp_bundle(destination, {".": files})
    return {
        "status": "inputs_prepared",
        "task_family": "charge_post",
        "workdir": str(destination),
        "source_structure": str(source),
        "submission_performed": False,
        "mode": "lobster_reference" if lobster else "elf",
        "input_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()},
    }


def verify_charge_difference_incars(workdir: Path, density_paths: list[Path]) -> None:
    from pymatgen.io.vasp.inputs import Incar

    settings = []
    for path in density_paths:
        incar_path = path.with_name("INCAR").resolve()
        if not incar_path.is_relative_to(workdir) or not incar_path.is_file():
            raise ValueError("charge_difference_matching_incar_required")
        incar = Incar.from_file(incar_path)
        if "ENCUT" not in incar:
            raise ValueError("charge_difference_explicit_encut_required")
        dipole = (incar.get("LDIPOL", False), incar.get("IDIPOL", 0), incar.get("DIPOL"))
        if (dipole[0] or dipole[1]) and dipole[2] is None:
            raise ValueError("charge_difference_explicit_dipole_center_required")
        settings.append((incar["ENCUT"], *dipole))
    if any(entry != settings[0] for entry in settings[1:]):
        raise ValueError("charge_difference_incar_encut_or_dipole_mismatch")


def _prepare_charge_difference_fragments(workdir: Path, settings: JsonDict) -> JsonDict:
    from servers.vasp_family_checks import parse_incar

    explicit_geometry = "system_structure" in settings
    if (explicit_geometry and "system" in settings) or (
        not explicit_geometry and "fft_grid" in settings
    ):
        raise ValueError("choose_chgcar_or_structure_with_explicit_fft_grid")
    source = (workdir / settings["system_structure" if explicit_geometry else "system"]).resolve()
    if not source.is_relative_to(workdir) or not source.is_file():
        raise ValueError("charge_reference_file_required_under_workdir")
    plan = charge_difference_fragment_plan(
        source,
        settings["adsorbate_indices"],
        fft_grid=tuple(settings["fft_grid"]) if explicit_geometry else None,
    )
    reference_name = settings.get("reference_inputs")
    output_name = settings.get("output_directory")
    if name := settings.get("nbands_reference_outcar"):
        outcar = (workdir / name).resolve()
        reference_incar = (outcar.parent / "INCAR").resolve()
        if (
            not outcar.is_relative_to(workdir)
            or not outcar.is_file()
            or not reference_incar.is_relative_to(workdir)
            or not reference_incar.is_file()
        ):
            raise ValueError("nbands_reference_outcar_and_incar_required_under_workdir")
        plan["nbands_review"] = charge_difference_nbands_review(
            outcar,
            explicit_nbands="NBANDS" in parse_incar(reference_incar),
        )
    if not output_name:
        if reference_name is not None:
            raise ValueError("charge_reference_inputs_require_output_directory")
        return plan
    path = workdir / output_name
    destination = path.parent.resolve() / path.name
    if not destination.is_relative_to(workdir) or destination == workdir:
        raise ValueError("charge_fragment_destination_required_under_workdir")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("charge_fragment_output_directory_exists")

    if reference_name is not None:
        reference = (workdir / reference_name).resolve()
        if not reference.is_relative_to(workdir) or not reference.is_dir():
            raise ValueError("charge_reference_input_directory_required_under_workdir")
        for filename in ("INCAR", "KPOINTS", "POTCAR"):
            if not (reference / filename).resolve().is_relative_to(workdir):
                raise ValueError(f"charge_reference_input_outside_workdir:{filename}")
        try:
            bundles = charge_difference_fragment_inputs(plan, reference)
        except ValueError as exc:
            if str(exc) != "charge_parent_density_neutral_paw_mismatch":
                raise
            return {
                "status": "BLOCK", "blockers": ["charge_fragment_preparation_failed"],
                "reason": str(exc), "parent_density": plan["parent_density"],
                "next_actions": [
                    "Check the parent CHGCAR, PAW datasets and electron count. "
                    "For charged models, choose fragment electron counts explicitly outside this neutral preparation."
                ],
            }
        plan["reference_input_directory"] = str(reference)
    else:
        bundles = {
            role: {"POSCAR": fragment["poscar"].encode()}
            for role, fragment in plan["fragments"].items()
        }

    publish_new_vasp_bundle(destination, bundles)
    for role, files in bundles.items():
        fragment = plan["fragments"][role]
        fragment["structure_path"] = str(destination / role / "POSCAR")
        fragment["input_files"] = {name: str(destination / role / name) for name in files}
        if reference_name is not None:
            fragment["project_prepare_arguments"] = {
                "engine": "vasp",
                "task_family": "static",
                "workdir": str(destination / role),
            }
    plan["status"] = "inputs_prepared" if reference_name is not None else "prepared"
    return plan


def publish_new_vasp_bundle(destination: Path, bundles: dict[str, dict[str, bytes]]) -> None:
    from servers.vasp_input_compiler import _publish_vasp_compiled_inputs

    with TemporaryDirectory(prefix=".chem-vasp-bundle-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "inputs"
        staging.mkdir(mode=0o700)
        for role, files in bundles.items():
            output = staging / role
            output.mkdir(exist_ok=True)
            _publish_vasp_compiled_inputs(output, files)
        destination.mkdir(mode=0o700)
        try:
            staging.replace(destination)
        except OSError:
            destination.rmdir()
            raise
