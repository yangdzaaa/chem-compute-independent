"""Optional ASE, atomsk and packmol structure conversion and bulk generation."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import stat
import tempfile
from pathlib import Path

from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER, CIF_SYMMETRY_CONFLICT
from chem_mcp_shared import B_DRIVE_MAIN_PYTHON, JsonDict, local_command_path

MAIN_PYTHON = str(B_DRIVE_MAIN_PYTHON)


PYTHON_SNIPPET = """
import importlib
from importlib.metadata import PackageNotFoundError, version
mods = {}
for name, module, symbol in (("ase", "ase", "Atoms"), ("pymatgen", "pymatgen.core", "Structure")):
    try:
        mod = importlib.import_module(module)
        getattr(mod, symbol)
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = getattr(mod, "__version__", "unknown")
        mods[name] = {"available": True, "version": installed, "checked": module + "." + symbol}
    except Exception as exc:
        mods[name] = {"available": False, "error": type(exc).__name__ + ": " + str(exc)}
print(__import__("json").dumps(mods, ensure_ascii=False))
"""


def structure_python_probe(arguments: JsonDict, *, process_executor) -> JsonDict:
    result = process_executor(
        command=[MAIN_PYTHON, "-c", PYTHON_SNIPPET],
        workdir=tempfile.gettempdir(),
        timeout_seconds=int(arguments.get("timeout_seconds") or 60),
        tool_id="python-structure-probe",
        env_id="main-python",
        side_effect_level="P1_local_process",
        qualification_boundary="structure library import probe only",
    )
    if result["status"] == "completed":
        result["libraries"] = json.loads(result["stdout"])
    return result


_ASE_EXCLUSIVE_WRITE = """
import os, tempfile
from pathlib import Path
from ase.io import write as _ase_write
def write(filename, atoms, *, verify=None, **kwargs):
    destination = Path(filename).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(str(destination))
    with tempfile.TemporaryDirectory(prefix=".ase-new-", dir=destination.parent) as staging:
        staged = Path(staging) / destination.name
        _ase_write(str(staged), atoms, **kwargs)
        if verify is not None:
            verify(staged)
        os.link(staged, destination)
"""


def ase_with_core() -> str:
    """Use this server's occupancy and constraint checks in the ASE Python process."""
    from chem_compute_core import project_constraints

    root = str(Path(project_constraints.__file__).resolve().parents[1])
    return (
        _ASE_EXCLUSIVE_WRITE
        + f"\nimport sys\nsys.path.insert(0, {root!r})\n"
        + "from chem_compute_core.project_cif_io import require_ordered_ase_sites\n"
    )


def _reviewed_adsorption_copy(arguments: JsonDict, *, process_executor) -> JsonDict:
    """Export only the deterministic a,b translation from the original POSCAR review."""
    import hashlib

    from chem_compute_core.file_output import PinnedOutputDirectory
    from chem_compute_vasp.structure_review_vasp_input import validate_vasp_selective_flags
    from chem_mcp_shared import is_remote_sensitive_content_name

    from servers.structure_geometry import (
        _adsorption_geometry_digest,
        adsorption_periodic_representation,
    )
    from servers.structure_poscar import _parse_poscar_bytes

    review = arguments["adsorption_periodic_review"]
    allowed = {"input_path", "output_path", "input_format", "output_format", "timeout_seconds", "adsorption_periodic_review"}
    if set(arguments) - allowed or any(arguments.get(k, "vasp") != "vasp" for k in ("input_format", "output_format")):
        raise ValueError("adsorption_periodic_copy_requires_single_ordered_poscar")
    root = os.environ.get("CHEM_COMPUTE_PROJECT_ROOT")
    if not root or not Path(root).is_absolute():
        raise ValueError("adsorption_periodic_copy_requires_project_root")
    project = Path(root).resolve(strict=True)
    source, target = (project / arguments[k] for k in ("input_path", "output_path"))
    for path in (source, target):
        if not path.is_relative_to(project) or ".." in path.parts or is_remote_sensitive_content_name(path.name):
            raise ValueError("adsorption_periodic_copy_outside_project")
    with PinnedOutputDirectory(source.parent) as directory:
        raw, _ = directory.read_bytes(source.name, max_bytes=32 * 1024 * 1024)
    structure = _parse_poscar_bytes(raw)
    validate_vasp_selective_flags(raw.splitlines(), require_species=True)
    ids = review["adsorbate_indices"]
    if not ids or any(type(i) is not int or not 0 <= i < len(structure["fractional"]) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("adsorption_periodic_copy_indices_invalid")
    periodic = adsorption_periodic_representation(structure, ids)
    binding = periodic["transform_review"]
    if binding != review["transform_review"] or periodic["status"] != "review":
        raise ValueError("adsorption_periodic_review_mismatch")
    # Preserve species blocks and Direct flags even for repeated element labels.
    lines = raw.decode().splitlines()
    mode = 7 + int(structure["selective_dynamics"])
    lines[mode] = "Direct"
    for i, point in enumerate(periodic["whole_system_fractional_preview"], mode + 1):
        lines[i] = " ".join([*map(str, point), *lines[i].split()[3:]])
    payload = ("\n".join(lines) + "\n").encode()
    parsed = _parse_poscar_bytes(payload)
    if _adsorption_geometry_digest(parsed, parsed["fractional"]) != binding["preview_geometry_sha256"]:
        raise ValueError("adsorption_periodic_copy_round_trip_mismatch")
    with tempfile.TemporaryDirectory(prefix="ase-periodic-") as scratch:
        staged = Path(scratch) / "POSCAR"
        staged.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        code = ase_with_core() + """
from hashlib import sha256
from ase.io import read
from chem_compute_core.file_output import PinnedOutputDirectory, publish_new_bytes
source, staged, target = map(Path, sys.argv[1:4])
with PinnedOutputDirectory(target.parent) as dest, PinnedOutputDirectory(source.parent) as src:
    read(staged, format="vasp")
    data = staged.read_bytes()
    raw, _ = src.read_bytes(source.name, max_bytes=32 * 1024 * 1024)
    if sha256(raw).hexdigest() != sys.argv[4] or sha256(data).hexdigest() != sys.argv[5]:
        raise ValueError("adsorption_periodic_copy_changed")
    dest.verify()
    publish_new_bytes(Path(target.name), data, parent_fd=dest.fd)
"""
        result = process_executor(
            command=[MAIN_PYTHON, "-c", code, str(source), str(staged), str(target), binding["source_poscar_sha256"], digest],
            workdir=str(target.parent), expected_outputs=[str(target)], tool_id="ase-convert",
            env_id="main-python", side_effect_level="P2_local_file_write",
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            qualification_boundary="Geometry only; recheck adsorption, external fields and absolute-origin settings.",
        )
    if result["status"] == "completed":
        result.update(output_sha256=digest, transform_review=binding, geometry_round_trip="verified",
                      whole_system_translation_fractional=periodic["whole_system_translation_fractional"])
    return result


def structure_convert_with_ase(arguments: JsonDict, *, process_executor) -> JsonDict:
    if "adsorption_periodic_review" in arguments:
        return _reviewed_adsorption_copy(arguments, process_executor=process_executor)
    with tempfile.TemporaryDirectory(prefix="ase-map-") as scratch:
        receipt = Path(scratch) / "conversion.json"
        result = _convert(arguments, process_executor, receipt)
        if receipt.is_file():
            metadata = json.loads(receipt.read_text(encoding="utf-8"))
            if result["status"] == "completed":
                result.update(metadata)
            elif "cif_selection" in metadata:
                result["cif_selection"] = metadata["cif_selection"]
        return result


def _convert(arguments: JsonDict, process_executor, receipt: Path) -> JsonDict:
    selector = arguments.get("mlip_frame")
    if "mlip_frame" in arguments and (
        not isinstance(selector, dict) or set(selector) != {"output_sha256", "structure_sha256"}
        or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in selector.values())
        or "frame" in arguments or "append_input_paths" in arguments
    ):
        raise ValueError("invalid_mlip_frame_selector")
    if arguments.get("append_input_paths") and "frame" in arguments:
        raise ValueError("trajectory_append_and_single_frame_are_mutually_exclusive")
    if "group_by_element" in arguments and (
        arguments.get("append_input_paths") or type(arguments["group_by_element"]) is not bool
    ):
        raise ValueError("element_grouping_requires_single_frame_and_boolean")
    # Source and portable MCP workers can have different import roots. Reuse
    # the standalone raw parser without loading the VASP plugin in ASE.
    vasp_spec = importlib.util.find_spec("chem_compute_vasp")
    parser_root = str(Path(vasp_spec.origin).parent) if vasp_spec and vasp_spec.origin else None
    code = (
        ase_with_core()
        + f"selector = {selector!r}\n"
        + f"vasp_parser_root = {parser_root!r}\n"
        + f"group_by_element = {arguments.get('group_by_element')!r}\n"
        + """
from ase.io import iread, read
from ase.io.formats import filetype, get_compression, open_with_compression
import json
from hashlib import file_digest, sha256
from chem_compute_core.project_structure_io import bound_sd_record, read_xyz_record, sd_atoms, selected_frame, xyz_frame_offsets
from chem_compute_core.project_structure_io import bind_trajectory_columns, declared_state, particle_columns, restore_trajectory_columns
from chem_compute_core.project_structure_io import local_charge_columns, verify_local_charges, potential_columns
input_path, output_path, input_format, output_format, frame, receipt = sys.argv[1:7]
append_paths = sys.argv[7:]
report = {}
source_sd = None
output_type = output_format or filetype(str(Path(output_path).absolute()), read=False)
def native_frame(image):
    if "native_ensemble_sha256" not in image.info:
        return {}
    return dict(native_ensemble_sha256=image.info["native_ensemble_sha256"],
                native_frame_index=int(image.info["native_frame_index"]))

def spin_annotation(image):
    value = image.info.get("spin")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value is not None:
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid_spin_annotation") from exc
    return value

def checked_format(source):
    fmt = input_format or filetype(source)
    if fmt == "vasp":
        if vasp_parser_root is None:
            raise ImportError("VASP raw input checks unavailable")
        if vasp_parser_root not in sys.path:
            sys.path.insert(0, vasp_parser_root)
        from structure_review_vasp_input import validate_vasp_selective_flags
        with open_with_compression(source, "rb") as stream:
            validate_vasp_selective_flags(stream)
    return fmt
def espresso_source(source):
    if vasp_parser_root is None:
        raise ImportError("PWscf constraint checks unavailable")
    if vasp_parser_root not in sys.path:
        sys.path.insert(0, vasp_parser_root)
    from structure_review_espresso_input import checked_espresso_structure
    with open_with_compression(source, "rb") as stream:
        raw = stream.read()
    image, labels, boundary = checked_espresso_structure(raw)
    if not append_paths:
        report.update(source_sha256=sha256(raw).hexdigest(), espresso_site_labels=labels)
        if boundary and output_type == "vasp":
            report["espresso_electronic_boundary"] = {
                "source": "&SYSTEM", "declared": boundary,
                "transferred_to_poscar": False, "physical_periodicity_inferred": False,
            }
    return image
def snapshots(source):
    fmt = checked_format(source)
    if fmt == "espresso-in":
        yield espresso_source(source)
        return
    if fmt in {"sdf","mol"}:
        raise ValueError("trajectory_target_or_source_not_supported")
    if fmt in {"xyz","extxyz"}:
        with open_with_compression(source,"rb") as stream:
            data = stream.read()
        for start,end in xyz_frame_offsets(data):
            image,meta = read_xyz_record(data[start:end],0)
            if "declared_bonds" in meta:
                raise ValueError("append_requires_unbound_trajectory")
            yield image
    else:
        for image in iread(source,index=":",format=fmt):
            if fmt=="traj":
                restore_trajectory_columns(image)
            yield image
if append_paths:
    if output_type in {"vasp","sdf","mol"} or checked_format(input_path) in {"sdf","mol"}:
        raise ValueError("trajectory_target_or_source_not_supported")
    atoms = []
    identity = None
    known_state = {}
    for source in [input_path, *append_paths]:
        count = 0
        for snapshot in snapshots(source):
            count += 1
            require_ordered_ase_sites(snapshot)
            signature = (tuple(snapshot.numbers), tuple(snapshot.pbc),particle_columns(snapshot))
            if identity is not None and identity != signature:
                raise ValueError("trajectory_atoms_or_periodicity_changed")
            for field, value in declared_state(snapshot).items():
                if known_state.setdefault(field, value) != value:
                    raise ValueError("trajectory_declared_state_changed")
            if output_type not in {"extxyz","traj"} and (
                known_state or signature[2] or native_frame(snapshot)
                or "spin" in snapshot.info or local_charge_columns(snapshot)
            ):
                raise ValueError("trajectory_identity_requires_extxyz_or_traj")
            identity = signature
            atoms.append(snapshot)
            if len(atoms) > 10000:
                raise ValueError("trajectory_frame_limit_exceeded")
        if not count:
            raise ValueError("trajectory_has_no_frames")
    if not atoms:
        raise ValueError("trajectory_has_no_frames")
else:
    fmt = checked_format(input_path)
    if selector and (fmt!="traj" or output_type!="vasp"):
        raise ValueError("mlip_frame_requires_traj_to_vasp")
    selected = int(frame) if frame else None
    if fmt == "cif" and output_type == "vasp":
        from chem_compute_core.project_cif_io import select_ordered_cif
        report["cif_selection"] = {}
        try:
            atoms = select_ordered_cif(input_path, selected, None, report["cif_selection"])
        finally:
            Path(receipt).write_text(json.dumps(report),encoding="utf-8")
    elif fmt == "espresso-in":
        selected_frame(1, selected, "multiple_structure_frames_require_explicit_frame_selection")
        atoms = espresso_source(input_path)
    elif fmt in {"sdf","mol","xyz","extxyz"}:
        with open_with_compression(input_path,"rb") as source:
            content = source.read()
        reader = sd_atoms if fmt in {"sdf","mol"} else read_xyz_record
        atoms, metadata = reader(content, selected)
        report.update(source_sha256=sha256(content).hexdigest(),
                      frame_index=metadata["frame_index"], frame_count=metadata["frame_count"])
        source_sd = bound_sd_record(atoms)
        if source_sd:
            report["sd_origin_check"]=metadata.get("sd_origin_check","consistent")
            for key in ("declared_parent","sd_spin"):
                if key in metadata:
                    report[key]=metadata[key]
            if output_type not in {"sdf","extxyz"}:
                raise ValueError("sd_graph_requires_extxyz_or_sdf")
            report.update(sd_record_sha256=sha256(source_sd[0]).hexdigest(),
                          sd_source=atoms.info["cc_sd_source"], sd_frame=int(atoms.info["cc_sd_frame"]),
                          donor_idx0=metadata["donor_idx0"], bond_count=len(metadata["declared_bonds"]),
                          atom_count=len(atoms), atom_order="selected_record_unchanged")
    elif fmt == "traj":
        from ase.io.trajectory import Trajectory
        with open_with_compression(input_path,"rb") as stream:
            before = os.fstat(stream.fileno())
            digest = file_digest(stream,"sha256").hexdigest()
            if selector and digest != selector["output_sha256"]:
                raise ValueError("mlip_trajectory_digest_mismatch")
            stream.seek(0)
            with Trajectory(stream) as trajectory:
                count = len(trajectory)
                if selector:
                    from chem_compute_core.project_structure_conversion import select_mlip_frame
                    selected = select_mlip_frame(trajectory, selector["structure_sha256"])
                    report["mlip_frame"] = selector
                index = selected_frame(count,selected,"multiple_structure_frames_require_explicit_frame_selection")
                atoms = trajectory[index]
                restore_trajectory_columns(atoms)
                after = os.stat(input_path)
                if (not os.path.samestat(before,after) or before.st_size != after.st_size
                        or before.st_mtime_ns != after.st_mtime_ns):
                    raise ValueError("trajectory_changed_during_read")
        report.update(source_sha256=digest,frame_index=index,frame_count=count)
    else:
        if selected is None:
            iterator = iread(input_path, format=fmt, index=":")
            atoms = next(iterator)
            if next(iterator, None) is not None:
                raise ValueError("multiple_structure_frames_require_explicit_frame_selection")
        else:
            atoms = read(input_path, format=fmt, index=selected)
    require_ordered_ase_sites(atoms)
    if fmt in {"xyz","extxyz","traj","sdf","mol"}:
        state=declared_state(atoms)
        if source_sd:
            state={"charge":source_sd[1]["charge"]["value"],
                   "multiplicity":source_sd[1]["spin_multiplicity"]["value"]}
        if state:
            report["source_declared_state"]=state
            if output_type not in {"traj","extxyz","sdf"} and (
                output_type!="xyz" or atoms.pbc.any()
            ):
                report["state_transfer"]="source_only"
        if native_frame(atoms):
            report["source_native_frame"]=native_frame(atoms)
            if output_type not in {"traj","extxyz"} and (
                output_type!="xyz" or atoms.pbc.any()
            ):
                report["native_frame_transfer"]="source_only"
        elif "spin" in atoms.info:
            report["source_spin_annotation"]=spin_annotation(atoms)
            if output_type not in {"traj","extxyz"}:
                report["spin_annotation_transfer"]="source_only"
        if local_charge_columns(atoms) and output_type not in {"traj","extxyz"}:
            report.update(local_charge_columns=sorted(local_charge_columns(atoms)),
                          local_charge_transfer="source_only")
        if output_type not in {"vasp","traj","extxyz"} and particle_columns(atoms):
            report["source_particle_columns"]=particle_columns(atoms)
    coordinate_export = output_type == "vasp" and fmt in {"xyz","extxyz","traj"}
    if group_by_element is not None and not coordinate_export:
        raise ValueError("element_grouping_requires_xyz_or_traj_to_vasp")
    if coordinate_export:
        from chem_compute_core.project_structure_conversion import order_for_poscar
        regroup = False if fmt == "traj" and group_by_element is None else group_by_element
        atoms, report["atom_mapping"] = order_for_poscar(atoms, group_by_element=regroup)
if output_type in {"sdf","mol"}:
    if not source_sd or output_type != "sdf" or get_compression(output_path)[1]:
        raise ValueError("sdf_requires_bound_molecular_graph")
    from chem_compute_core.file_output import publish_new_bytes
    report["output_sha256"] = sha256(source_sd[0]).hexdigest()
    Path(receipt).write_text(json.dumps(report), encoding="utf-8")
    publish_new_bytes(Path(output_path),source_sd[0])
    print("restored selected SD record")
    sys.exit(0)
output_name = Path(get_compression(output_path)[0]).name.upper()
images = atoms if append_paths else [atoms]
if output_type == "vasp" and output_name.split(".", 1)[0] != "CONTCAR":
    for image in images:
        image.set_momenta(None)
verify = None
write_options = {}
plain_header = {}
if output_type == "xyz" and not append_paths and not atoms.pbc.any():
    plain_header.update(report.get("source_declared_state",{}))
    plain_header.update(report.get("source_native_frame",{}))
    if "native_ensemble_sha256" in plain_header and "spin" in atoms.info:
        plain_header["spin"] = atoms.info["spin"]
    if plain_header:
        write_options["comment"]=" ".join(f"{k}={v}" for k,v in plain_header.items())
constrained = any(image.constraints for image in images)
if output_type=="traj":
    for image in images:
        bind_trajectory_columns(image)
typed = output_type in {"traj","extxyz"}
if not typed and output_type != "vasp" and any(potential_columns(image) for image in images):
    raise ValueError("site_potential_labels_require_extxyz_traj_or_poscar")
charges = sorted({key for image in images for key in local_charge_columns(image)}) if typed else []
check_identity = typed and any(
    particle_columns(image) or potential_columns(image) or declared_state(image) or native_frame(image)
    or "spin" in image.info for image in images)
periodic_poscar = output_type == "vasp" and ("espresso_site_labels" in report or "cif_selection" in report)
if constrained or "atom_mapping" in report or source_sd or check_identity or plain_header or charges or periodic_poscar:
    from chem_compute_core.project_constraints import (
        prepare_constrained_export, verify_constrained_export,
    )
    for image in images:
        prepare_constrained_export(image, output_type)
    def verify(staged):
        if plain_header:
            with open_with_compression(staged,"rb") as stream:
                exported,_ = read_xyz_record(stream.read(),0)
            if (declared_state(exported)!=report.get("source_declared_state",{})
                    or native_frame(exported)!=native_frame(atoms)):
                raise ValueError("identity_round_trip_mismatch")
            if "source_declared_state" in report:
                report["state_round_trip"]="verified"
            if native_frame(atoms):
                report["native_frame_round_trip"]="verified"
            report["output_sha256"]=sha256(staged.read_bytes()).hexdigest()
            Path(receipt).write_text(json.dumps(report),encoding="utf-8")
            return
        frames = iread(staged, index=":", format=output_type)
        for before, after in zip(images, frames, strict=True):
            verify_constrained_export(before, after, output_type)
            if output_type=="traj":
                restore_trajectory_columns(after)
            if charges:
                verify_local_charges(before,after)
            if check_identity:
                if (particle_columns(before)!=particle_columns(after)
                        or potential_columns(before)!=potential_columns(after)
                        or declared_state(before)!=declared_state(after)
                        or native_frame(before)!=native_frame(after)
                        or spin_annotation(before)!=spin_annotation(after)):
                    raise ValueError("identity_round_trip_mismatch")
            if source_sd and source_sd != bound_sd_record(after):
                raise ValueError("bound_sd_record_round_trip_mismatch")
        if check_identity:
            report["identity_round_trip"]="verified"
            if "source_native_frame" in report:
                report["native_frame_round_trip"]="verified"
            if "source_spin_annotation" in report:
                report["spin_annotation_transfer"]="verified"
        if charges:
            report.update(local_charge_columns=charges,local_charge_transfer="verified")
        if periodic_poscar:
            report["geometry_round_trip"] = "verified"
        if source_sd or "atom_mapping" in report or check_identity or charges or periodic_poscar:
            report["output_sha256"] = sha256(staged.read_bytes()).hexdigest()
            Path(receipt).write_text(json.dumps(report),encoding="utf-8")
Path(receipt).write_text(json.dumps(report), encoding="utf-8")
write(output_path, atoms, format=output_type, verify=verify, **write_options)
if constrained:
    print("constraint_round_trip_verified")
print(f"converted {len(atoms)} frames" if append_paths else f"converted {len(atoms)} atoms")
"""
    )
    input_format = str(arguments.get("input_format") or "")
    output_format = str(arguments.get("output_format") or "")
    workdir = str(Path(str(arguments["output_path"])).absolute().parent)
    result = process_executor(
        command=[
            MAIN_PYTHON,
            "-c",
            code,
            str(arguments["input_path"]),
            str(arguments["output_path"]),
            input_format,
            output_format,
            str(arguments["frame"]) if "frame" in arguments else "",
            str(receipt),
            *arguments.get("append_input_paths", []),
        ],
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[str(arguments["output_path"])],
        workdir=workdir,
        tool_id="ase-convert",
        env_id="main-python",
        side_effect_level="P2_local_file_write",
        qualification_boundary="ASE conversion result only",
    )
    if result["status"] == "completed":
        if "constraint_round_trip_verified" in result.get("stdout", ""):
            result["constraint_round_trip"] = "verified"
    elif "invalid_selective_dynamics_flags" in (result.get("stderr") or ""):
        result.update(
            blockers=["invalid_selective_dynamics_flags"],
            constraint_round_trip="blocked",
            output_written=False,
            next_actions=["Recover the source Direct T/F triplets before converting."],
        )
    elif CIF_SYMMETRY_CONFLICT in (result.get("stderr") or ""):
        result.update(
            blockers=[CIF_SYMMETRY_CONFLICT], output_written=False,
            next_actions=["Distinct elements coincide under the supplied CIF symmetry. "
                          "Check original site rows and symmetry before defining an ordered model."],
        )
    elif CIF_ORDER_BLOCKER in (result.get("stderr") or ""):
        result.update(
            blockers=[CIF_ORDER_BLOCKER],
            output_written=False,
            next_actions=["Preserve the source CIF and supply an explicit ordered site model."],
        )
    else:
        for reason in (
            "espresso_constraints_not_representable", "invalid_espresso_if_pos",
            "espresso_ordered_positions_required", "espresso_if_pos_readback_mismatch",
        ):
            if reason in (result.get("stderr") or ""):
                result.update(
                    blockers=[reason], constraint_round_trip="blocked", output_written=False,
                    next_actions=[
                        "Recover the original PWscf positions and complete binary if_pos triplets.",
                        "Keep native distance or angle constraints in the original calculation.",
                    ],
                )
                return result
        for reason in (
            "single_molecule_input_required",
            "invalid XYZ atom count or truncated frame",
            "truncated XYZ frame",
            "select a single XYZ frame with frame",
            "multiple_structure_frames_require_explicit_frame_selection",
            "cif_selected_structure_invalid", "cif_block_inventory_failed",
            "cif_source_changed", "structure_has_no_frames",
            "trajectory_changed_during_read",
            "mlip_frame_requires_traj_to_vasp", "mlip_trajectory_digest_mismatch",
            "mlip_frame_not_found", "mlip_frame_ambiguous",
            "element_grouping_requires_xyz_or_traj_to_vasp",
            "invalid_conformer_parent_mapping",
            "invalid_assembly_parent_mapping",
            "invalid_donor_idx0",
            "invalid_multiplicity",
            "conflicting_sd_spin",
            "declared_charge_disagrees_with_graph",
            "structure_frame_out_of_range",
            "sd_graph_requires_extxyz_or_sdf",
            "sdf_requires_bound_molecular_graph",
            "bound_sd_record_geometry_or_mapping_changed",
            "bound_sd_record_state_changed",
            "bound_sd_record_parent_redeclared",
            "bound_sd_record_donors_changed",
            "invalid_or_duplicate_atom_id",
            "invalid_or_duplicate_id",
            "invalid_or_duplicate_source_index",
            "duplicate_extxyz_key",
            "duplicate_sd_field",
            "duplicate_trajectory_key",
            "invalid_extxyz_properties",
            "invalid_extxyz_move_mask",
            "invalid_extxyz_pbc",
            "invalid_xyz_vectors",
            "invalid_extxyz_header",
            "unsupported_coordinate_unit",
            "invalid_electronic_state",
            "invalid_declared_charge",
            "conflicting_declared_charge",
            "invalid_native_frame_identity",
            "invalid_spin_annotation",
            "invalid_site_potential_label", "conflicting_site_potential_label_columns",
            "site_potential_element_mismatch", "element_grouping_would_merge_distinct_potentials",
            "distinct_potentials_in_one_poscar_block", "site_potential_labels_require_extxyz_traj_or_poscar",
            "invalid_local_charge_column",
            "local_charge_round_trip_mismatch",
            "invalid_declared_multiplicity",
            "conflicting_native_multiplicity",
            "bound_sd_record_origin_changed",
            "trajectory_particle_mapping_changed",
            "unexpected_trajectory_mapping",
            "trajectory_atoms_or_periodicity_changed",
            "trajectory_declared_state_changed",
            "trajectory_identity_requires_extxyz_or_traj",
            "identity_round_trip_mismatch",
        ):
            if reason in (result.get("stderr") or ""):
                result.update(blockers=[reason], output_written=False)
                return result
        for reason in (
            "constraint_basis_not_representable_in_target",
            "constraints_not_representable_in_target",
            "constrained_geometry_round_trip_mismatch",
            "constraint_round_trip_mismatch",
            "source_constraint_type_not_supported",
            "mixed_constraint_bases_not_supported",
            "fractional_constraints_require_full_rank_cell",
        ):
            if reason in (result.get("stderr") or ""):
                result.update(
                    blockers=[reason],
                    constraint_round_trip="blocked",
                    output_written=False,
                    next_actions=[
                        "Use the original constrained structure or export an ASE .traj file.",
                        "For VASP input retain the original POSCAR/CONTCAR and Direct flags.",
                    ],
                )
                break
    return result


def structure_build_bulk_with_ase(arguments: JsonDict, *, process_executor) -> JsonDict:
    cubic = arguments.get("cubic", False)
    a = arguments.get("a")
    if type(cubic) is not bool:
        raise ValueError("cubic must be boolean")
    if a is not None and (type(a) not in (int, float) or not math.isfinite(a) or a <= 0):
        raise ValueError("a must be a positive finite lattice constant in angstrom")
    code = (
        _ASE_EXCLUSIVE_WRITE
        + """
from ase.build import bulk
import sys
symbol, crystalstructure, a_text, output_path, output_format, cubic = sys.argv[1:7]
atoms = bulk(symbol, crystalstructure or "fcc", a=float(a_text) if a_text else None, cubic=cubic=="1")
write(output_path, atoms, format=output_format or None)
print(f"built {symbol} {crystalstructure or 'fcc'} atoms={len(atoms)}")
"""
    )
    workdir = str(Path(str(arguments["output_path"])).absolute().parent)
    result = process_executor(
        command=[
            MAIN_PYTHON,
            "-c",
            code,
            str(arguments["symbol"]),
            str(arguments.get("crystalstructure") or "fcc"),
            str(a) if a is not None else "",
            str(arguments["output_path"]),
            str(arguments.get("output_format") or ""),
            "1" if cubic else "0",
        ],
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=[str(arguments["output_path"])],
        workdir=workdir,
        tool_id="ase-build-bulk",
        env_id="main-python",
        side_effect_level="P2_local_file_write",
        qualification_boundary="ASE structure generation result only",
    )
    result.update(
        cubic_requested=cubic,
        lattice_constant_source="explicit_angstrom" if a is not None else "ase_reference",
        surface_input_review="Confirm a conventional cell before choosing Miller indices.",
    )
    return result


def _new_output_ready(requested: Path, target: Path) -> bool:
    try:
        if requested.resolve(strict=True) != target:
            return False
        info = requested.lstat()
    except (OSError, RuntimeError):
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0 and info.st_nlink == 1


def _new_outputs(tool: str, workdir: Path, outputs: list[str]) -> dict[Path, Path]:
    if not workdir.is_absolute() or not workdir.is_dir():
        raise ValueError(f"{tool}_existing_absolute_workdir_required")
    root = workdir.resolve(strict=True)
    paths: dict[Path, Path] = {}
    for output in outputs:
        path = workdir / output
        target = path.parent.resolve() / path.name
        if not target.is_relative_to(root) or target in paths:
            raise ValueError(f"{tool}_distinct_workdir_outputs_required")
        if path.is_symlink() or path.exists():
            raise FileExistsError(f"{tool}_output_exists")
        paths[target] = path
    return paths


def structure_run_atomsk(arguments: JsonDict, *, process_executor) -> JsonDict:
    args = [str(arg) for arg in arguments.get("args") or ["--help"]]
    workdir = Path(arguments.get("workdir") or "")
    outputs = [str(path) for path in arguments.get("expected_outputs") or []]
    if "--create" in args and not outputs:
        raise ValueError("atomsk_create_expected_outputs_required")
    if any(arg.lower() in {"-ow", "--overwrite", "-overwrite"} for arg in args):
        raise ValueError("atomsk_overwrite_not_supported")
    paths = _new_outputs("atomsk", workdir, outputs)
    result = process_executor(
        command=[local_command_path("atomsk"), *args],
        workdir=str(workdir),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=outputs,
        tool_id="atomsk",
        env_id="windows-wrapper" if os.name == "nt" else "local-command",
        side_effect_level="P2_local_science_tool",
        qualification_boundary="atomsk command result only",
    )
    if result["status"] != "completed":
        return result
    # Atomsk can print both "terminated successfully" and a non-zero
    # error summary while returning exit code zero. Keep the process receipt.
    failure = None
    diagnostics = "\n".join(result.get(key) or "" for key in ("stdout", "stderr"))
    if re.search(r"(?mi)^\s*\|?\s*X!X\s+ERROR(?:\s*:|S\s*:\s*[1-9])", diagnostics):
        failure = "atomsk_reported_error"
    elif not all(_new_output_ready(path, target) for target, path in paths.items()):
        failure = "atomsk_expected_output_missing_or_empty"
    if failure:
        result.update(
            status="failed",
            failure_class=failure,
            blockers=[failure],
            next_actions=[
                "Check Atomsk diagnostics and output names. Preserve any partial files "
                "and retry with unused output paths in a fresh directory."
            ],
        )
    return result


def structure_run_packmol(arguments: JsonDict, *, process_executor) -> JsonDict:
    args = [str(arg) for arg in arguments.get("args") or []]
    stdin_path = None
    if len(args) == 2 and args[0] in {"-i", "--input"}:
        stdin_path = args[1]
        args = []
    stdin_text = arguments.get("stdin_text")
    if stdin_text is not None and stdin_path is not None:
        raise ValueError("stdin_text and stdin_path are mutually exclusive")
    # Packmol 21 rewinds unit 5 while sizing the system. Pipes cannot seek.
    if stdin_text is not None:
        with tempfile.TemporaryDirectory(prefix="packmol-") as scratch:
            source = Path(scratch) / "packmol.inp"
            source.write_text(stdin_text, encoding="utf-8")
            return _run_packmol(arguments, args, str(source), process_executor)
    return _run_packmol(arguments, args, stdin_path, process_executor)


def _run_packmol(
    arguments: JsonDict, args: list[str], stdin_path: str | None, process_executor
) -> JsonDict:
    outputs = [str(path) for path in arguments.get("expected_outputs") or []]
    paths = _new_outputs("packmol", Path(arguments.get("workdir") or ""), outputs)
    result = process_executor(
        command=[packmol_binary_path(), *args],
        workdir=arguments.get("workdir"),
        timeout_seconds=int(arguments.get("timeout_seconds") or 120),
        expected_outputs=outputs,
        tool_id="packmol",
        env_id="windows-wrapper" if os.name == "nt" else "local-command",
        side_effect_level="P2_local_science_tool",
        stdin_path=stdin_path,
        qualification_boundary="packmol command result only",
    )
    if result["status"] == "completed" and not all(
        _new_output_ready(path, target) for target, path in paths.items()
    ):
        failure = "packmol_expected_output_missing_or_empty"
        result.update(status="failed", failure_class=failure, blockers=[failure])
    return result


def packmol_binary_path() -> str:
    try:
        from packmol.cli import get_binary_path

        return str(get_binary_path())
    except (ImportError, FileNotFoundError):
        return local_command_path("packmol")
