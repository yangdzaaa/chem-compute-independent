"""Native VASP project actions using the existing scientific parsers."""

from __future__ import annotations

import hashlib
import os
from io import BytesIO, TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar

from chem_compute_core.contracts import ArtifactReceipt
from chem_compute_core.project_engine import NativeProjectEngine, project_source, resource_blockers
from chem_compute_core.runtime_support import quote_linux

from chem_compute_vasp.input_validation import (
    check_relax,
    check_static,
    normalize_task_family,
    parse_potcar_metadata_bytes,
    render_vasp_slurm_script,
)
from chem_compute_vasp.parse import VaspRealOutputDirectoryRequest, parse_vasp_real_output_directory
from chem_compute_vasp.text_output import stream_outcar_summary

_BASE_OUTPUTS = ("OUTCAR", "OSZICAR", "CONTCAR", "vasprun.xml", "vasp.out", "vasp.err", "DOSCAR", "EIGENVAL")
_ELECTRONIC_OUTPUTS = ("CHGCAR", "WAVECAR", "PROCAR", "LOCPOT", "AECCAR0", "AECCAR1", "AECCAR2",
                       "ELFCAR", "WAVEDER", "vaspwave.h5", "vaspout.h5")
_ELECTRONIC_INPUTS = {"CHGCAR", "WAVECAR"}


def _project_family(arguments: Any) -> str:
    family = str(arguments.get("task_family") or "default").lower()
    if family in {"band", "dos", "hse", "gw", "bader", "elf", "locpot"}:
        return family
    if family in {"default", "sp", "single_point"}:
        return "static"
    if family in {"opt", "optimization"}:
        return "relax"
    return normalize_task_family(family)


def _electronic_inputs(contents: dict[str, bytes], arguments: Any, incar: Any, structure: Any,
                       kpoints: Any, family: str) -> dict[str, Any]:
    spec = arguments.get("scientific_spec") or {}
    if not isinstance(spec, dict):
        raise ValueError("vasp_scientific_spec_must_be_an_object")
    expected = spec.get("vasp_parent_artifacts", {})
    if not isinstance(expected, dict) or expected.keys() - _ELECTRONIC_INPUTS:
        raise ValueError("vasp_parent_artifacts_must_map_chgcar_or_wavecar_to_sha256")
    selected = _ELECTRONIC_INPUTS & contents.keys()
    istart = incar.get("ISTART", 0)
    icharg = incar.get("ICHARG", 2)
    required = set()
    if istart in {1, 2, 3}:
        required.add("WAVECAR")
    if icharg in {1, 11}:
        required.add("CHGCAR")
    if istart == 3:
        raise ValueError("vasp_istart3_requires_specialized_tmpcar_restart")
    line_mode = kpoints.style.name.lower() == "line_mode"
    if family == "band" and (icharg != 11 or not line_mode):
        raise ValueError("vasp_band_requires_icharg11_and_line_mode_kpoints")
    if family == "dos" and line_mode:
        raise ValueError("vasp_dos_requires_brillouin_zone_sampling")
    if required - selected:
        raise ValueError("vasp_electronic_input_missing:" + ",".join(sorted(required - selected)))
    if selected != expected.keys() or selected != required:
        raise ValueError("vasp_electronic_inputs_require_matching_parent_hashes_and_incar")
    observed = {}
    for name in sorted(selected):
        raw = contents[name]
        digest = hashlib.sha256(raw).hexdigest()
        if not raw or expected[name] != digest:
            raise ValueError("vasp_parent_artifact_hash_mismatch:" + name)
        write_tag = {"CHGCAR": "LCHARG", "WAVECAR": "LWAVE"}[name]
        if incar.get(write_tag) is not False:
            raise ValueError("vasp_parent_input_requires_explicit_no_overwrite:" + write_tag)
        observed[name] = {"sha256": digest, "bytes": len(raw)}
    if "CHGCAR" in selected:
        import numpy as np
        from ase.io.vasp import read_vasp_configuration

        try:
            with TextIOWrapper(BytesIO(contents["CHGCAR"]), encoding="utf-8") as stream:
                parent = read_vasp_configuration(stream)
                grid = next(line.split() for line in stream if line.strip())
                if len(grid) != 3 or any(int(size) <= 0 for size in grid):
                    raise ValueError("invalid_grid")
                if not next(line for line in stream if line.strip()).split():
                    raise ValueError("empty_grid")
        except (IndexError, StopIteration, ValueError) as exc:
            raise ValueError("vasp_chgcar_geometry_or_grid_header_invalid") from exc
        if (list(parent.symbols) != [site.specie.symbol for site in structure.structure]
                or not np.allclose(parent.cell.array, structure.structure.lattice.matrix, rtol=0, atol=1e-6)):
            raise ValueError("vasp_chgcar_cell_or_species_mismatch")
        delta = parent.get_scaled_positions(wrap=False) - structure.structure.frac_coords
        if np.any(abs(delta - np.rint(delta)) > 1e-5):
            raise ValueError("vasp_chgcar_geometry_mismatch")
    return observed


class VaspProjectEngine(NativeProjectEngine):
    engine_id = "vasp"
    adapter_version = "chem.compute.vasp.native-project.v1"
    analysis_version = "vasp.output.real_directory.v2"
    analysis_reads_bytes = True
    analysis_input_files = ("POSCAR",)
    capabilities: ClassVar[dict[str, Any]] = {
        "input_mode": "complete_local_native_bundle",
        "supported_task_families": ["static", "single_point", "relax", "optimization", "band", "dos"],
        "recovery_modes": ["original", "final_geometry"],
        "limitations": ["Requires local POSCAR, INCAR, KPOINTS and POTCAR; POTCAR content is never returned.",
            "Remote VASPKIT POTCAR generation and specialized NEB/restart workflows retain the existing MCP adapter.",
            "Engine software availability is not established by registration."],
    }

    def call(self, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
        plan = (arguments.get("_project_preparation_plan") or {}).get("check", {})
        if action in {"submit", "collect", "analyze"} and plan.get("prepared_task_family") not in {
            None, _project_family(arguments)
        }:
            return {"status": "blocked", "blockers": ["vasp_task_family_changed_check_stale"], "can_submit": False}
        if action == "collect" and not arguments.get("artifact_names"):
            arguments = {**arguments, "artifact_names": list(_BASE_OUTPUTS)}
        return super().call(action, arguments)

    def sources(self, arguments: Any) -> Any:
        source = arguments.get("source_directory")
        selected = arguments.get("input_path") or arguments.get("input_file")
        if source:
            root = project_source(arguments, source)
        elif selected:
            root = project_source(arguments, selected).parent
        else:
            raise ValueError("vasp_source_directory_or_poscar_required")
        files = {name: root / name for name in ("POSCAR", "INCAR", "KPOINTS", "POTCAR")}
        if selected:
            structure = project_source(arguments, selected)
            if structure.name not in {"POSCAR", "CONTCAR"} and structure.suffix.lower() not in {".vasp", ".poscar"}:
                raise ValueError("vasp_selected_native_structure_required")
            files["POSCAR"] = structure
        if not files["POTCAR"].is_file():
            raise ValueError("native_vasp_remote_potcar_preparation_not_connected_supply_complete_local_bundle")
        for value in arguments.get("input_paths") or []:
            path = project_source(arguments, value)
            if path.name in files and path != files[path.name]:
                raise ValueError("input_basename_conflict")
            files[path.name] = path
        return files

    def check(self, contents: Any, arguments: Any) -> Any:
        from pymatgen.io.vasp.inputs import Incar, Kpoints, Poscar

        required = {"POSCAR", "INCAR", "KPOINTS", "POTCAR"}
        blockers = ["vasp_native_input_missing:" + name for name in sorted(required - contents.keys())]
        if blockers:
            return {"blockers": blockers}
        structure = Poscar.from_str(contents["POSCAR"].decode("utf-8"))
        incar = Incar.from_str(contents["INCAR"].decode("utf-8"))
        kpoints = Kpoints.from_str(contents["KPOINTS"].decode("utf-8"))
        potential = parse_potcar_metadata_bytes(contents["POTCAR"])
        if potential["symbols"] != structure.site_symbols or potential["dataset_end_count"] != len(structure.site_symbols):
            blockers.append("potcar_order_or_dataset_count_mismatch")
        if int(incar.get("IMAGES", 0)):
            blockers.append("neb_requires_existing_specialized_project_handler")
        family = _project_family(arguments)
        if family not in {"static", "relax", "band", "dos"}:
            blockers.append("native_vasp_project_task_family_not_connected")
        conflicts = contents.keys() & ((set(_BASE_OUTPUTS) | set(_ELECTRONIC_OUTPUTS)) - _ELECTRONIC_INPUTS)
        if conflicts:
            blockers.append("vasp_prepared_input_conflicts_with_output:" + ",".join(sorted(conflicts)))
        parent_inputs = _electronic_inputs(contents, arguments, incar, structure, kpoints, family)
        task_family_check = (check_relax if family == "relax" else check_static)(
            Path(arguments["workdir"]), {key: str(value) for key, value in incar.items()}, {},
            {"failure_class": "not_enough_output"}, "preflight")
        blockers.extend(task_family_check.get("blockers") or [])
        resources = resource_blockers(arguments)
        script = self.script(arguments) if not resources else None
        return {"blockers": blockers, "warnings": [], "can_submit": not blockers and not resources,
                "configuration_blockers": resources, "engine_adapter_version": self.adapter_version,
                "input_file": "POSCAR", "atom_count": len(structure.structure),
                "task_family_check": task_family_check,
                "prepared_task_family": family,
                "parent_artifact_inputs": parent_inputs,
                "species": structure.site_symbols, "incar_tags": dict(incar),
                "kpoints_style": str(kpoints.style),
                "potential_metadata": {key: potential[key] for key in ("symbols", "dataset_end_count", "potential_family")},
                "slurm_script_sha256": hashlib.sha256(script.encode()).hexdigest() if script else None}

    def script(self, arguments: Any) -> Any:
        resources = arguments["resources"]
        name = str(arguments.get("job_name") or arguments["task_id"])
        module = str(arguments.get("module") or os.environ.get("CHEM_COMPUTE_VASP_MODULE") or "")
        executable = str(arguments.get("executable") or os.environ.get("CHEM_COMPUTE_VASP_EXECUTABLE") or "vasp_std")
        script = render_vasp_slurm_script(workdir=arguments["remote_workdir"], job_name=name,
            partition=resources["partition"], node="", runtime=resources, module=module, executable=executable)
        script = script.replace("#SBATCH --nodelist=\n", "")
        script = script.replace("set -euo pipefail\n", "\n".join([
            f"#SBATCH --mem={str(resources['mem']).upper().removesuffix('B')}", "#SBATCH --output=vasp.out",
            "#SBATCH --error=vasp.err", "set -euo pipefail", ""]))
        if not module:
            script = script.replace("module load \n", "")
        launcher = str(arguments.get("launcher") or "srun")
        if launcher not in {"srun", "mpirun"}:
            raise ValueError("launcher_must_be_srun_or_mpirun")
        launch = [launcher]
        if launcher == "srun" and arguments.get("mpi_type"):
            launch.append("--mpi=" + arguments["mpi_type"])
        if launcher == "mpirun":
            launch.extend(["-np", str(resources["ntasks"])])
        launch.append(executable)
        script = script.replace("srun " + executable, " ".join(quote_linux(value) for value in launch))
        if arguments.get("mpi_library"):
            script = script.replace("set -euo pipefail\n", "set -euo pipefail\nexport I_MPI_PMI_LIBRARY=" + quote_linux(arguments["mpi_library"]) + "\n")
        return script

    def output_names(self, arguments: Any) -> Any:
        plan = (arguments.get("_project_preparation_plan") or {}).get("check", {})
        parent_inputs = plan.get("parent_artifact_inputs", {})
        return [name for name in (*_BASE_OUTPUTS, *_ELECTRONIC_OUTPUTS) if name not in parent_inputs]

    def log_names(self, arguments: Any) -> Any:
        return ["OSZICAR", "OUTCAR", "vasp.out", "vasp.err"]

    def recovery_artifact_name(self, arguments: Any) -> Any:
        return "CONTCAR"

    def adjust_recovery_inputs(self, inputs: Any, arguments: Any) -> Any:
        from chem_compute_vasp.calculation_analysis import (
            adjust_relaxation_incar,
            relaxation_overrides,
        )

        raw, changes = adjust_relaxation_incar(inputs["INCAR"], relaxation_overrides(arguments))
        return {**inputs, "INCAR": raw}, changes

    def final_geometry_inputs(self, inputs: Any, output: Any, arguments: Any) -> Any:
        import numpy as np
        from pymatgen.io.vasp.inputs import Incar, Poscar

        original = Poscar.from_str(inputs["POSCAR"].decode("utf-8"))
        observed_bytes = output.read_bytes()
        observed = Poscar.from_str(observed_bytes.decode("utf-8"))
        if ([str(site.specie) for site in original.structure] !=
            [str(site.specie) for site in observed.structure]):
            raise ValueError("vasp_final_geometry_site_mapping_mismatch")
        if (not np.isfinite(observed.structure.cart_coords).all()
            or not np.isfinite(observed.structure.lattice.matrix).all()
            or observed.structure.volume <= 0):
            raise ValueError("vasp_final_geometry_invalid")
        # CONTCAR preserves VASP's site order. A geometry continuation must
        # preserve its selective-dynamics mask as well as the element order.
        original_mask = (np.asarray(original.selective_dynamics, dtype=bool)
                         if original.selective_dynamics is not None
                         else np.ones((len(original.structure), 3), dtype=bool))
        observed_mask = (np.asarray(observed.selective_dynamics, dtype=bool)
                         if observed.selective_dynamics is not None
                         else np.ones((len(observed.structure), 3), dtype=bool))
        if not np.array_equal(original_mask, observed_mask):
            raise ValueError("vasp_final_geometry_constraints_changed")
        incar = Incar.from_str(inputs["INCAR"].decode("utf-8"))
        if (int(incar.get("ISTART", 0)) > 0 or int(incar.get("ICHARG", 2)) in {1, 11}
            or incar.get("LPARD", False)
            or set(inputs) & {"WAVECAR", "CHGCAR", "WAVEDER", "TMPCAR"}):
            raise ValueError("vasp_final_geometry_electronic_restart_requires_specialized_route")
        return {**inputs, "POSCAR": observed_bytes}

    def progress(self, logs: Any, arguments: Any) -> Any:
        from chem_compute_vasp.calculation_analysis import incar_values
        from chem_compute_vasp.oszicar_electronic import parse_oszicar_electronic_history

        texts = {item["name"]: item.get("text", "") for item in logs}
        oszicar: dict[str, Any] = next((item for item in logs if item.get("name") == "OSZICAR"), {})
        history = {"status": "unavailable", "reason": "oszicar_not_observed"}
        if oszicar.get("status") == "observed":
            text = texts.get("OSZICAR", "")
            if not text:
                history["reason"] = "oszicar_empty"
            elif oszicar.get("truncated"):
                history["reason"] = "oszicar_tail_requires_complete_header"
            else:
                # The source-bound parser accepts verified artifacts, not raw
                # text. Materialize only this bounded observation temporarily;
                # an empty/partial log must never prevent the log view itself.
                data = text.encode("utf-8")
                parent = arguments.get("evidence_root") or os.environ.get("CHEM_COMPUTE_EVIDENCE_ROOT")
                with TemporaryDirectory(prefix="vasp-log-observation-", dir=parent) as directory:
                    path = Path(directory) / "OSZICAR"
                    path.write_bytes(data)
                    artifact = ArtifactReceipt(artifact_id="workbench-oszicar-observation",
                        uri=str(path), sha256=hashlib.sha256(data).hexdigest(), byte_size=len(data),
                        media_type="text/plain", role="observation")
                    try:
                        history = parse_oszicar_electronic_history(artifact)
                    except ValueError as exc:
                        history = {"status": "unavailable", "reason": str(exc)}
        return {"status": "observed", "percentage": None, "electronic_history": history,
                "source_files": [{key: item[key] for key in ("name", "tail_sha256", "mtime_ns", "truncated") if key in item} for item in logs],
                "observed_incar": incar_values(texts.get("OUTCAR", ""))}

    def parse(self, workdir: Path, arguments: Any) -> Any:
        contents = arguments.get("_analysis_bytes") or {}
        package = parse_vasp_real_output_directory(VaspRealOutputDirectoryRequest(
            task_id=arguments["task_id"], run_label=workdir.name, output_directory=str(workdir)), contents=contents)
        payload = package.model_dump(mode="json")
        summary = stream_outcar_summary(workdir / "OUTCAR", poscar_path=workdir / "POSCAR", contents=contents.get("OUTCAR"))
        analysis = {"energy_ev": summary.get("total_energy_ev"),
            "max_force_ev_per_ang": summary.get("max_force_ev_per_ang"), "outcar_summary": summary,
            "convergence": payload["parsed_result"]["data"].get("convergence_summary"),
            "scientific_warnings": list(payload.get("parser_quality_gate", {}).get("blockers") or []),
            "qualification_ceiling": "not_qualified"}
        geometry = workdir / "CONTCAR"
        structures = ([{"role": "observed", "format": "vasp", "source_name": "CONTCAR",
                        "data": contents["CONTCAR"].decode("utf-8") if "CONTCAR" in contents else geometry.read_text(encoding="utf-8")}]
                      if geometry.is_file() and geometry.stat().st_size <= 2_000_000 else [])
        return {"status": "analyzed", "result": payload, "details": {"analysis": payload},
                "analysis_result": analysis,
                "visualization_structures": structures,
                "output_parsed": True, "parser_contract": "vasp.output.real_directory.v2",
                "warnings": payload.get("limitations", [])}
