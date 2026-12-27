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

from chem_compute_core.project_cif_io import CIF_ORDER_BLOCKER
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


def structure_convert_with_ase(arguments: JsonDict, *, process_executor) -> JsonDict:
    if arguments.get("append_input_paths") and "frame" in arguments:
        raise ValueError("trajectory_append_and_single_frame_are_mutually_exclusive")
    # Source and portable MCP workers can have different import roots. Reuse
    # the standalone raw parser without loading the VASP plugin in ASE.
    vasp_spec = importlib.util.find_spec("chem_compute_vasp")
    parser_root = str(Path(vasp_spec.origin).parent) if vasp_spec and vasp_spec.origin else None
    code = (
        ase_with_core()
        + f"vasp_parser_root = {parser_root!r}\n"
        + """
from ase.io import iread, read
from ase.io.formats import filetype, get_compression, open_with_compression
input_path, output_path, input_format, output_format, frame = sys.argv[1:6]
append_paths = sys.argv[6:]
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
if append_paths:
    atoms = []
    identity = None
    for source in [input_path, *append_paths]:
        for snapshot in iread(source, index=":", format=checked_format(source)):
            require_ordered_ase_sites(snapshot)
            signature = (tuple(snapshot.numbers), tuple(snapshot.pbc))
            if identity is not None and identity != signature:
                raise ValueError("trajectory_atoms_or_periodicity_changed")
            identity = signature
            atoms.append(snapshot)
            if len(atoms) > 10000:
                raise ValueError("trajectory_frame_limit_exceeded")
    if not atoms:
        raise ValueError("trajectory_has_no_frames")
else:
    atoms = read(input_path, format=checked_format(input_path), index=int(frame) if frame else None)
    require_ordered_ase_sites(atoms)
output_type = output_format or filetype(str(Path(output_path).absolute()), read=False)
output_name = Path(get_compression(output_path)[0]).name.upper()
images = atoms if append_paths else [atoms]
if output_type == "vasp" and output_name.split(".", 1)[0] != "CONTCAR":
    for image in images:
        image.set_momenta(None)
verify = None
if any(image.constraints for image in images):
    from chem_compute_core.project_constraints import (
        prepare_constrained_export, verify_constrained_export,
    )
    for image in images:
        prepare_constrained_export(image, output_type)
    def verify(staged):
        frames = iread(staged, index=":", format=output_type)
        for before, after in zip(images, frames, strict=True):
            verify_constrained_export(before, after, output_type)
write(output_path, atoms, format=output_type, verify=verify)
if verify is not None:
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
    elif CIF_ORDER_BLOCKER in (result.get("stderr") or ""):
        result.update(
            blockers=[CIF_ORDER_BLOCKER],
            output_written=False,
            next_actions=["Preserve the source CIF and supply an explicit ordered site model."],
        )
    else:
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
