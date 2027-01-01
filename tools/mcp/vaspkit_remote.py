"""Cluster-side VASP recovery using the installed VASPKIT and shared audits."""

from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from chem_compute_core.project_structure_surface import periodic_normal_gap, surface_frame
from chem_compute_vasp.calculation_analysis import (
    OUTCAR_METHOD_ARRAYS,
    _atom_index,
    _distance_bounds,
    _geometry_tolerance,
    _pair_indices,
    _read_endpoint,
    _read_single_vasp,
    adjust_relaxation_incar,
    compare_geometry_text,
    incar_values,
    outcar_method_setting_matches,
    outcar_scalar_setting_matches,
    relaxation_overrides,
)
from chem_compute_vasp.electronic_native import (
    MAX_LINE_BYTES,
    numbers,
    parse_doscar,
    parse_eigenval,
    spectral_lines,
)
from chem_compute_vasp.endpoint_identity import (
    _components,
    _distance_rows,
    _hydrogen_assignment,
    _indices,
    distance_roundoff,
    endpoint_images,
    hydrogen_assignments,
    image_cell,
    image_distances,
    surface_contacts,
    surface_periodicity,
)
from chem_compute_vasp.execution_settings import METHOD_TAGS
from chem_compute_vasp.force_metrics import poscar_mask_text
from chem_compute_vasp.periodic_sampling import periodic_flags
from chem_compute_vasp.structure_tail import is_ionic_velocity_block
from chem_compute_vasp.text_output import observe_outcar_completion
from chem_compute_vasp.vaspkit_runtime import (
    VASPKIT_FIXED_STRUCTURE,
    vaspkit_task_error,
    vaspkit_version_from_output,
)
from chem_mcp_shared import (
    quote_linux,
    remote_python_functions,
)
from servers import structure, vasp
from servers.structure import parse_poscar, resolve_selective_dynamics_policy
from servers.structure_poscar import strip_poscar_velocity_block
from servers.vasp import (
    parse_potcar_metadata_bytes,
    vaspkit_constraint_menu,
    vaspkit_constraint_readback,
)


def analysis_script(*, root, workdir, task, inputs, outputs, timeout, analysis_dir):
    config = {"root": root, "workdir": workdir, "task": task,
              "inputs": inputs, "outputs": outputs, "timeout": timeout, "analysis_dir": analysis_dir}
    native = ""
    if "DOSCAR" in inputs and "INCAR" in inputs:
        # These are uncompressed, fixed-name files. Ship the same bounded
        # readers without requiring a package installation on the cluster.
        native = "\n".join([
            "from contextlib import contextmanager",
            "from io import BytesIO",
            f"MAX_LINE_BYTES = {MAX_LINE_BYTES}",
            "def open_grid(path): return path.open('rb')",
            remote_python_functions(
                spectral_lines, numbers, parse_doscar, parse_eigenval, incar_values,
                observe_outcar_completion, vaspkit_source_tables,
            ),
        ])
    helpers = remote_python_functions(
        vaspkit_task_error, vaspkit_version_from_output, _run_vaspkit,
        vaspkit_table_summary, dos_table_blocker, vaspkit_band_gap_summary, _table_digest, analyze_on_cluster,
    )
    return "\n".join([
        "set -euo pipefail",
        "python3 - " + quote_linux(json.dumps(config)) + " <<'PY'",
        "import hashlib, json, math, os, re, shutil, subprocess, sys, tempfile, time",
        "from pathlib import Path",
        native,
        helpers,
        "print(json.dumps(analyze_on_cluster(json.loads(sys.argv[1])), allow_nan=False))",
        "PY",
    ])


def vaspkit_source_tables(source, task):
    """Require complete source tables even if VASPKIT would exit zero."""
    dos = parse_doscar(source / "DOSCAR")
    if not dos["total_dos_complete"] or dos["total_dos_columns"] not in (3, 5):
        raise ValueError("vaspkit_doscar_incomplete")
    with (source / "INCAR").open("rb") as stream:
        settings = stream.read(1024 * 1024 + 1)
    if len(settings) > 1024 * 1024:
        raise ValueError("vaspkit_incar_size_limit")
    tags = incar_values(settings.decode("utf-8", "replace"))
    spinor = any(tags.get(tag, "").strip(".").upper() in {"T", "TRUE", "1", "YES"}
                 for tag in ("LSORBIT", "LNONCOLLINEAR"))
    spin = "1" if spinor else tags.get("ISPIN")
    if spin in {"1", "2"} and 1 + 2 * int(spin) != dos["total_dos_columns"]:
        raise ValueError("vaspkit_spin_channels_mismatch")
    if task in {"911", "211", "252"}:
        bands = parse_eigenval(source / "EIGENVAL")
        if not bands["band_table_complete"]:
            raise ValueError("vaspkit_eigenval_incomplete")
        if 1 + 2 * bands["spin_channels"] != dos["total_dos_columns"]:
            raise ValueError("vaspkit_spin_channels_mismatch")
    if task == "911":
        state = {"completed": False, "reached_required_accuracy": False}
        with (source / "OUTCAR").open("rb") as stream:
            block = stream.read(1024 * 1024)
            header = block.decode("utf-8", "replace")
            # Never compare the first run's dimensions to another run's
            # completion marker. Keep only the partial line and a short tail.
            runs, partial, tail = 0, b"", b""
            while block:
                tail = tail[-65536:] + block
                lines, _, partial = (partial + block).rpartition(b"\n")
                if len(partial) > MAX_LINE_BYTES:
                    raise ValueError("vaspkit_outcar_line_too_long")
                if b"vasp." in lines:
                    runs += len(re.findall(rb"(?m)^[ \t]*vasp\.\d", lines))
                block = stream.read(1024 * 1024)
            if runs + bool(re.match(rb"[ \t]*vasp\.\d", partial)) > 1:
                raise ValueError("vaspkit_multiple_outcar_runs")
            observe_outcar_completion(state, tail[-65536:].decode("utf-8", "replace"))
        if not state["completed"]:
            raise ValueError("vaspkit_outcar_incomplete")
        # Check VASP's execution echoes, not the user's commented input listing.
        dimensions = re.search(r"k-points\s+NKPTS\s*=\s*(\d+).*?\bNBANDS\s*=\s*(\d+)", header)
        if dimensions:
            for field, count, observed in (
                ("NKPTS", bands["kpoint_count"], dimensions[1]),
                ("NBANDS", bands["band_count"], dimensions[2]),
            ):
                if int(observed) != count:
                    raise ValueError("vaspkit_outcar_spectrum_mismatch:" + field)
        nedos = re.search(r"number of dos\s+NEDOS\s*=\s*(\d+)", header)
        if nedos and int(nedos[1]) != dos["point_count"]:
            raise ValueError("vaspkit_outcar_spectrum_mismatch:NEDOS")
        ispin = re.search(r"(?m)^\s*ISPIN\s*=\s*([12])\s+spin polarized", header)
        if ispin and not spinor and int(ispin[1]) != bands["spin_channels"]:
            raise ValueError("vaspkit_spin_channels_mismatch")
        ibrion = re.search(r"(?m)^\s*IBRION\s*=\s*(-?\d+)\s+ionic relax", header)
        if (ibrion[1] if ibrion else tags.get("IBRION")) in {"5", "6", "7", "8"}:
            raise ValueError("vaspkit_response_not_static_spectrum")
        if ibrion and tags.get("IBRION") and ibrion[1] != tags["IBRION"]:
            raise ValueError("vaspkit_outcar_spectrum_mismatch:IBRION")
    return dos


def vaspkit_table_summary(name, lines):
    rows = 0
    grid = hashlib.sha256() if "DOS" in name else None
    last_row = None
    label_header = False
    for raw in lines:
        fields = raw.split()
        if name == "KLABELS" and fields[:1] == ["K-Label"]:
            label_header = True
            continue
        if not fields or fields[0].startswith(("#", "*")):
            continue
        if name == "KLABELS" and len(fields) >= 2:
            fields = fields[1:]
        try:
            row = [float(field) for field in fields]
        except ValueError as exc:
            raise ValueError("vaspkit_table_unparseable:" + name) from exc
        if len(row) < (1 if name == "KLABELS" else 2) or not all(map(math.isfinite, row)):
            raise ValueError("vaspkit_table_unparseable:" + name)
        if last_row is not None and (
            len(row) != len(last_row)
            or (grid is not None and row[0] <= last_row[0])
        ):
            raise ValueError("vaspkit_table_unparseable:" + name)
        if grid is not None:
            # Compare all printed energies, independent of whitespace and signed zero.
            grid.update(((row[0] or 0.0).hex() + "\n").encode("ascii"))
        rows += 1
        last_row = row
    min_rows = 2 if name in {"BAND.dat", "REFORMATTED_BAND.dat"} else 1
    if rows < min_rows or (name == "KLABELS" and not label_header):
        raise ValueError("vaspkit_table_unparseable:" + name)
    result = {"rows": rows, "last_abscissa": last_row[0], "last_ordinates": last_row[1:5]}
    if grid is not None:
        result.update(energy_grid_sha256=grid.hexdigest(), columns=len(last_row))
    return result


def dos_table_blocker(task, summaries, dos=None):
    if task not in {"111", "116"}:
        return None
    counts = {item["rows"] for item in summaries}
    if len(counts) != 1:
        return "vaspkit_dos_output_length_mismatch"
    if len({item["energy_grid_sha256"] for item in summaries}) != 1:
        return "vaspkit_dos_output_grid_mismatch"
    if dos and dos["point_count"] not in counts:
        return "vaspkit_dos_output_length_mismatch"
    widths = {item["columns"] for item in summaries}
    if len(widths) != 1 or (task == "111" and dos and (dos["total_dos_columns"] + 1) // 2 not in widths):
        return "vaspkit_dos_output_columns_mismatch"
    return None


def vaspkit_band_gap_summary(output, fermi=None):
    rows = {}
    fermi_source = "VASPKIT"
    for name, label in (
        ("band_gap_ev", "Band Gap (eV)"), ("vbm_ev", "Eigenvalue of VBM (eV)"),
        ("cbm_ev", "Eigenvalue of CBM (eV)"), ("fermi_energy_ev", "Fermi Energy (eV)"),
    ):
        match = re.search(r"(?m)^\s*" + re.escape(label) + r":([^\r\n]+)", output)
        if match:
            try:
                values = [float(field) for field in match[1].split()]
            except ValueError:
                return None
        elif name == "fermi_energy_ev" and fermi is not None:
            fermi_source = "DOSCAR"
            values = [fermi] * len(rows["band_gap_ev"])
        else:
            return None
        if len(values) not in {1, 2, 3} or not all(map(math.isfinite, values)):
            return None
        rows[name] = values
    count = len(rows["band_gap_ev"])
    if any(len(values) != count for values in rows.values()):
        return None
    summary = {name: values[-1] for name, values in rows.items()}
    summary["fermi_energy_source"] = fermi_source
    character = re.search(r"(?m)^\s*Band Character:\s*([^\r\n]+)", output)
    if character:
        summary["band_character"] = character[1].strip()
    if count > 1:
        summary["spin_channels"] = {
            spin: {name: values[index] for name, values in rows.items()}
            for index, spin in enumerate(("up", "down", "total")[:count])
        }
        if count == 2:
            summary = {key: value for key, value in summary.items() if key not in rows}
    for name, label in (
        ("vbm_cbm_band_indexes", "Band Indexes"),
        ("vbm_cbm_kpoint_indexes", "Kpt Indexes"),
    ):
        match = re.search(r"(?m)^\s*" + label + r" of VBM & CBM:\s*(\d+)\s+(\d+)", output)
        if match:
            summary[name] = [int(match[1]), int(match[2])]
    return summary


def _table_digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("remote_vaspkit_analysis_destination_conflict")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze_on_cluster(config):
    scratch = None
    written = False
    try:
        root, source = Path(config["root"]), Path(config["workdir"])
        if (
            source.resolve() != source or root.resolve() != root
            or root not in source.parents or not source.is_dir()
        ):
            raise ValueError("remote_vaspkit_workdir_unavailable_or_unsafe")
        inputs = {}
        input_identity = {}

        def bind(name):
            path = source / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError("remote_vaspkit_input_missing_or_unsafe:" + name)
            stat = path.stat()
            inputs[name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            input_identity[name] = {"sha256": _table_digest(path), "bytes": stat.st_size, "path": str(path)}

        for name in config["inputs"]:
            bind(name)
        task = config["task"]
        timeout = config["timeout"]
        destination = Path(config["analysis_dir"])
        if (destination.parent != root / "analyses" or destination.resolve() != destination
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*_\d{2,}", destination.name)):
            raise ValueError("remote_vaspkit_analysis_directory_invalid")
        dos = vaspkit_source_tables(source, task) if "DOSCAR" in inputs and "INCAR" in inputs else None
        deadline = time.monotonic() + timeout
        while True:
            scratch = Path(tempfile.mkdtemp(prefix="chem-vaspkit-" + task + "-"))
            for name in inputs:
                (scratch / name).symlink_to(source / name)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("remote_vaspkit_timeout")
            try:
                output = _run_vaspkit(scratch, ["vaspkit", "-task", task], timeout=remaining)
                break
            except ValueError as exc:
                # Some 1.3.0 binaries also probe PROCAR for total DOS. Avoid
                # hashing a large projection file unless this build needs it.
                if (str(exc) != "vaspkit_procar_required" or task not in {"111", "116"}
                        or "PROCAR" in inputs or not (source / "PROCAR").exists()):
                    raise
                bind("PROCAR")
                shutil.rmtree(str(scratch))
        version = vaspkit_version_from_output(output)
        for name, identity in inputs.items():
            path = source / name
            stat = path.stat()
            if path.is_symlink() or (stat.st_ino, stat.st_size, stat.st_mtime_ns) != identity:
                raise ValueError("remote_vaspkit_input_changed:" + name)
        if task == "911":
            summary = vaspkit_band_gap_summary(output, dos["fermi_energy"])
            if summary is None:
                raise ValueError("vaspkit_band_gap_summary_not_parseable")
            return {"status": "completed", "version": version, "artifacts": [],
                    "analysis_summary": summary, "files_written": False, "exit_code": 0,
                    "input_identity": input_identity}
        expected = config["outputs"]
        if task == "116":
            with (source / "INCAR").open(encoding="utf-8", errors="replace") as incar:
                settings = incar.read(1024 * 1024)
            spin_values = re.findall(
                r"(?im)(?:^|;)\s*ISPIN\s*=\s*([12])\b",
                re.sub(r"[#!][^\r\n]*", "", settings),
            )
            stem = "LDOS_ELEMENTS" if version == "1.3.0" else "PDOS_ELEMENTS"
            suffixes = ["_UP.dat", "_DW.dat"] if spin_values[-1:] == ["2"] else [".dat"]
            expected = [stem + suffix for suffix in suffixes]
        artifacts = []
        for name in expected:
            path = scratch / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise ValueError("remote_vaspkit_output_missing:" + name)
            with path.open(encoding="utf-8") as file:
                summary = vaspkit_table_summary(name, file)
            artifacts.append({"name": name, "path": str(path), "size": path.stat().st_size,
                              "sha256": _table_digest(path), "summary": summary, "exists": True})
        blocker = dos_table_blocker(task, [item["summary"] for item in artifacts], dos)
        if blocker:
            raise ValueError(blocker)
        # Preflight the whole set. An existing ITDOS must not leave a new
        # TDOS beside an unrelated result on a blocked retry.
        for item in artifacts:
            path = destination / item["name"]
            item["reused"] = path.exists() or path.is_symlink()
            if item["reused"] and _table_digest(path) != item["sha256"]:
                raise ValueError("remote_vaspkit_analysis_destination_conflict")
        destination.mkdir(parents=True, exist_ok=True)
        for item in artifacts:
            path = destination / item["name"]
            if not item["reused"]:
                with tempfile.NamedTemporaryFile(dir=destination) as output_file:
                    with Path(item["path"]).open("rb") as input_file:
                        shutil.copyfileobj(input_file, output_file)
                    output_file.flush()
                    try:
                        os.link(output_file.name, path)
                        written = True
                    except FileExistsError:
                        item["reused"] = True
            item["path"] = str(path)
            if _table_digest(path) != item["sha256"]:
                raise ValueError("remote_vaspkit_analysis_readback_conflict")
        return {"status": "completed", "version": version, "artifacts": artifacts,
                "files_written": written, "exit_code": 0, "output_dir": str(destination),
                "source_dir": str(source), "task": task, "temporary_cleanup": "removed",
                "input_identity": input_identity}
    except (ValueError, IndexError, OSError) as exc:
        detail = str(exc)
        blocker = detail if re.fullmatch(r"[a-z][a-zA-Z0-9_:.]+", detail) else "remote_vaspkit_analysis_failed"
        return {"status": "failed", "blockers": [blocker], "artifacts": [], "files_written": written}
    finally:
        if scratch is not None:
            shutil.rmtree(str(scratch), ignore_errors=True)


def _recovery_zip(*iterables, strict=False):
    """Retain equal-length checks in helpers deployed on Python before 3.10."""
    import builtins
    from itertools import zip_longest

    if not strict:
        yield from builtins.zip(*iterables)  # noqa: B905 - also deployed to Python 3.6
        return
    marker = object()
    for row in zip_longest(*iterables, fillvalue=marker):
        if any(value is marker for value in row):
            raise ValueError("recovery_geometry_length_mismatch")
        yield row


def _recovery_math(module: Any) -> Any:
    """Support the three-component slab projection on Python before 3.12."""
    if hasattr(module, "sumprod"):
        return module
    from types import SimpleNamespace

    def sumprod(left: list[float], right: list[float]) -> float:
        return math.fsum(a * b for a, b in zip(left, right, strict=True))

    return SimpleNamespace(**vars(module), sumprod=sumprod)


def _collected_geometry_check(source, record, config, *, partial=None):
    """Check the exact parent bytes locally when the job already has a collected endpoint."""
    from servers.authorization import assert_no_reparse_path

    directory = (record.get("context") or {}).get("workdir")
    if not directory or not source.get("project_root") or (not partial and record.get("output_origin") != "collected"):
        return None
    expected = {"POSCAR": config["parent_hashes"].get("POSCAR"), "CONTCAR": config["contcar_hash"]}
    if not all(isinstance(d, str) and re.fullmatch(r"[a-f0-9]{64}", d) for d in expected.values()):
        return None
    root = Path(source["project_root"]).resolve()
    folder = root / directory
    if ".." in folder.parts or not folder.is_relative_to(root):
        raise ValueError("recovery_local_geometry_outside_project")
    texts = {}
    for name, digest in expected.items():
        path = Path(partial["local_path"]) if partial and name == "CONTCAR" else folder / name
        assert_no_reparse_path(root, path)
        if not path.exists():
            return None
        data = _read_source(path.parent, name)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("recovery_local_geometry_changed:" + name)
        texts[name] = data.decode("utf-8")
    try:
        check = compare_geometry_text(texts["POSCAR"], texts["CONTCAR"], config["spec"])
    except ImportError:
        return None  # Retain the remote reader on clients without the science dependencies.
    kind = "hash_bound_partial_pair" if partial else "hash_bound_local_pair"
    return dict(check, verification_source=kind, source_sha256=expected)


def _recovery_config(source, arguments, record, *, old, new):
    spec = dict(source.get("scientific_spec") or {})
    if spec.get("frozen_parent_path"):
        from servers.authorization import assert_no_reparse_path

        root = Path(source["project_root"]).resolve()
        path = Path(spec.pop("frozen_parent_path")).absolute()
        assert_no_reparse_path(root, path)
        if not path.is_file() or not 0 < path.stat().st_size <= 32_768:
            raise ValueError("remote_geometry_frozen_reference_unavailable_or_oversized")
        spec["frozen_parent_text"] = path.read_text(encoding="utf-8")
    input_hashes = {
        name: details["sha256"].removeprefix("sha256:")
        for name, details in (record.get("input_identity") or {}).items()
        if name in {"POSCAR", "INCAR", "KPOINTS", "POTCAR"} and details.get("sha256")
    }
    family = vasp.normalize_potential_family(
        arguments.get("potential_family") or source.get("potential_family")
    )
    raw_mapping = arguments.get("potential_mapping", source.get("potential_mapping"))
    mapping = vasp.normalize_potential_mapping(raw_mapping)
    if raw_mapping is not None and (
        not mapping
        or any(
            not re.fullmatch(r"[A-Z][a-z]?", element)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", potential)
            for element, potential in mapping.items()
        )
    ):
        raise ValueError("vaspkit_potential_mapping_invalid")
    config = {
        "root": posixpath.normpath(source["remote_root"]),
        "old": posixpath.normpath(old),
        "new": posixpath.normpath(new),
        "spec": spec,
        "policy": arguments.get("selective_dynamics_policy"),
        "family": family,
        "mapping": mapping,
        "parent_hashes": input_hashes,
        "contcar_hash": ((record.get("output_identity") or {}).get("CONTCAR") or {})
        .get("sha256", "").removeprefix("sha256:"),
        "incar_overrides": relaxation_overrides(arguments),
    }
    return config


def recovery_preview(source, arguments, record, *, old, new):
    """Inspect only local evidence; never imply a remote directory or job is ready."""
    from chem_compute_ops.project_task_store import partial_vasp_artifacts, task_recovery_card

    config = _recovery_config(source, arguments, record, old=old, new=new)
    review = {
        "remote_verified": False,
        "scheduler_terminal_confirmed": record.get("scheduler_terminal_confirmed") is True,
        "unrecorded_input_hashes": sorted({"POSCAR", "INCAR", "KPOINTS", "POTCAR"} - config["parent_hashes"].keys()),
    }
    if task_recovery_card(record)["next_action"] == "reconcile":
        return dict(review, status="identity_unresolved", next_tool="chem_compute_project_reconcile")
    if not review["scheduler_terminal_confirmed"]:
        return dict(review, status="terminal_unconfirmed", next_tool="chem_compute_project_status")
    partial = partial_vasp_artifacts(record).get("CONTCAR")
    if partial:
        # Preview only: this digest does not replace the original collection identity.
        config["contcar_hash"] = partial["local_sha256"]
    check = _collected_geometry_check(source, record, config, partial=partial)
    if check is None:
        missing = [name for name, value in (("POSCAR", config["parent_hashes"].get("POSCAR")),
                                           ("CONTCAR", config["contcar_hash"])) if not value]
        return dict(review, status="geometry_unverified", missing_hashes=missing,
                    required_pair=["POSCAR", "CONTCAR"], next_tool="chem_compute_project_tasks")
    return dict(review, status="geometry_blocked" if check["blockers"] else "local_geometry_checked",
                geometry=check)


def recovery_script(source, arguments, record, *, old, new):
    config = _recovery_config(source, arguments, record, old=old, new=new)
    # Never accept an asserted check from MCP arguments or a previous assessment.
    if arguments.get("execute") is True:
        config["collected_geometry"] = _collected_geometry_check(source, record, config)
    helpers = remote_python_functions(
        _recovery_zip,
        _recovery_math,
        _read_single_vasp,
        _read_endpoint,
        _atom_index,
        _pair_indices,
        _geometry_tolerance,
        _distance_bounds,
        periodic_flags,
        surface_periodicity,
        distance_roundoff,
        image_cell,
        endpoint_images,
        image_distances,
        _distance_rows,
        _hydrogen_assignment,
        hydrogen_assignments,
        _indices,
        _components,
        surface_contacts,
        poscar_mask_text,
        compare_geometry_text,
        outcar_scalar_setting_matches,
        outcar_method_setting_matches,
        incar_values,
        adjust_relaxation_incar,
        structure.invert_3x3,
        structure.cart_to_frac,
        structure.frac_to_cart,
        is_ionic_velocity_block,
        structure._parse_poscar_bytes,
        strip_poscar_velocity_block,
        parse_poscar,
        structure.normalize_selective_dynamics_policy,
        surface_frame,
        periodic_normal_gap,
        structure.infer_slab_layers,
        resolve_selective_dynamics_policy,
        vasp.poscar_geometry_matches,
        vaspkit_constraint_menu,
        vaspkit_constraint_readback,
        parse_potcar_metadata_bytes,
        vaspkit_version_from_output,
        vaspkit_task_error,
        _read_source,
        _run_vaspkit,
        _potential_matches,
        _recover_in_workdir,
        recover_on_cluster,
    )
    return "\n".join([
        "set -euo pipefail",
        "python3 - " + quote_linux(json.dumps(config, ensure_ascii=True)) + " <<'PY'",
        "import hashlib, io, json, math, re, shutil, subprocess, sys, tempfile",
        "from collections import Counter",
        "from pathlib import Path",
        f"VASPKIT_FIXED_STRUCTURE = {VASPKIT_FIXED_STRUCTURE!r}",
        f"METHOD_TAGS = {tuple(sorted(METHOD_TAGS))!r}",
        f"OUTCAR_METHOD_ARRAYS = {tuple(sorted(OUTCAR_METHOD_ARRAYS))!r}",
        helpers,
        "if sys.version_info < (3, 10): zip = _recovery_zip",
        "ScientificEditError = ValueError",
        "math = _recovery_math(math)",
        "print(json.dumps(recover_on_cluster(json.loads(sys.argv[1])), allow_nan=False))",
        "PY",
    ])


def _read_source(folder, name, limit=8_000_000):
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("remote_recovery_missing_or_unsafe:" + name)
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("remote_recovery_empty_or_oversized:" + name)
    return data


def _run_vaspkit(folder, args, menu=None, timeout=45):
    try:
        result = subprocess.run(
            args, cwd=str(folder), input=menu or "", encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise ValueError("remote_vaspkit_or_pty_unavailable") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("remote_vaspkit_timeout") from exc
    error = vaspkit_task_error(result.stdout)
    if error:
        raise ValueError(error)
    if result.returncode:
        raise ValueError("remote_vaspkit_nonzero_exit")
    return result.stdout


def _potential_matches(metadata, symbols, config):
    mapping = {
        item["element"]: item["potential"] for item in metadata.get("potential_mapping") or []
    }
    family = (metadata.get("potential_family") or "").replace("PAW_", "", 1)
    return (
        metadata["symbols"] == symbols
        and metadata["dataset_end_count"] == len(symbols)
        and set(mapping) == set(symbols)
        and bool(family)
        and (not config["family"] or family == config["family"])
        and (config["mapping"] is None or mapping == config["mapping"])
    )


def _recover_in_workdir(scratch, contents, potcar, symbols, config):
    for name, data in contents.items():
        (scratch / name).write_bytes(data)
    constraint = None
    version = None
    if config["policy"] is not None:
        original = parse_poscar(scratch / "POSCAR")
        resolved = resolve_selective_dynamics_policy(original, config["policy"])
        if resolved["status"] != "PASS":
            raise ValueError(",".join(resolved["blockers"]))
        if resolved["expected_fixed_indices"]:
            version = vaspkit_version_from_output(_run_vaspkit(scratch, ["vaspkit", "-help"]))
            menu = vaspkit_constraint_menu(resolved, version=version)
            _run_vaspkit(
                scratch, ["script", "-qefc", "stty -echo && exec vaspkit", "/dev/null"],
                "\n".join([*menu, "0", "0"]) + "\n",
            )
            generated = _read_source(scratch, VASPKIT_FIXED_STRUCTURE)
            fixed = scratch / VASPKIT_FIXED_STRUCTURE
            blocker = vaspkit_constraint_readback(
                original, parse_poscar(fixed), resolved["expected_flags"]
            )
            if blocker:
                raise ValueError(blocker)
            fixed.replace(scratch / "POSCAR")
            contents["POSCAR"] = generated
            constraint = {
                **resolved["summary"], "task_code": "402", "menu_mode": menu[3],
                "version": version, "status": "verified", "interactive_transport": "remote_tty",
            }
        else:
            if any(not all(row) for row in original["selective_flags"]):
                raise ValueError("vaspkit_constraint_cannot_clear_all_flags")
            constraint = {**resolved["summary"], "status": "verified", "mode": "all_atoms_mobile"}
    metadata = parse_potcar_metadata_bytes(potcar or b"")
    if potcar and _potential_matches(metadata, symbols, config):
        action = "reused_parent"
        (scratch / "POTCAR").write_bytes(potcar)
    else:
        mapping = config["mapping"]
        if mapping is None:
            _run_vaspkit(scratch, ["vaspkit", "-task", "103"])
        else:
            if set(mapping) != set(symbols):
                raise ValueError("vaspkit_potential_mapping_species_mismatch")
            _run_vaspkit(scratch, ["vaspkit"], "\n".join(["104", *(mapping[s] for s in symbols)]) + "\n")
        potcar = _read_source(scratch, "POTCAR", 64 * 1024 * 1024)
        metadata = parse_potcar_metadata_bytes(potcar)
        if not _potential_matches(metadata, symbols, config):
            raise ValueError("remote_geometry_potcar_verification_failed")
        action = "generated_with_vaspkit"
    contents["POTCAR"] = potcar
    identity = {}
    for name, expected in contents.items():
        actual = _read_source(scratch, name, 64 * 1024 * 1024 if name == "POTCAR" else 8_000_000)
        digest = hashlib.sha256(actual).hexdigest()
        if digest != hashlib.sha256(expected).hexdigest():
            raise ValueError("remote_geometry_input_changed:" + name)
        identity[name] = {"sha256": digest, "bytes": len(actual)}

    return identity, constraint, {
        "action": action, "content_redacted": True,
        "potential_family": metadata["potential_family"],
        "potential_mapping": metadata["potential_mapping"],
        "dataset_end_count": metadata["dataset_end_count"],
        "titles": re.findall(r"(?m)^\s*TITEL\s*=\s*([^\r\n]{1,160})", potcar.decode("latin-1")),
        **identity["POTCAR"],
    }


def recover_on_cluster(config):
    try:
        root, parent, child = (Path(config[key]) for key in ("root", "old", "new"))
        if any(path.resolve() != path for path in (root, parent, child)):
            raise ValueError("remote_recovery_path_identity_conflict")
        if not parent.is_dir() or root not in parent.parents or root not in child.parents:
            raise ValueError("remote_recovery_path_outside_project")
        if child == parent or parent in child.parents or child.exists():
            raise ValueError("remote_recovery_destination_conflict")
        geometry = _read_source(parent, "CONTCAR")
        original = _read_source(parent, "POSCAR")
        contents = {
            "INCAR": _read_source(parent, "INCAR"), "KPOINTS": _read_source(parent, "KPOINTS"),
            "POSCAR": geometry,
        }
        potcar_path = parent / "POTCAR"
        potcar = (
            _read_source(parent, "POTCAR", 64 * 1024 * 1024)
            if potcar_path.exists() or potcar_path.is_symlink() else None
        )
        parent_data = dict(contents, POSCAR=original, POTCAR=potcar)
        hashes = {name: hashlib.sha256(data).hexdigest()
                  for name, data in parent_data.items() if data is not None}
        source_hash = hashlib.sha256(geometry).hexdigest()
        if config.get("contcar_hash") and source_hash != config["contcar_hash"]:
            raise ValueError("remote_recovery_parent_output_changed:CONTCAR")
        for name, digest in config["parent_hashes"].items():
            if hashes.get(name) != digest:
                raise ValueError("remote_recovery_parent_input_changed:" + name)
        contents["INCAR"], changes = adjust_relaxation_incar(
            contents["INCAR"], config.get("incar_overrides", {})
        )
        settings = incar_values(contents["INCAR"].decode("utf-8"))
        if settings.get("ISTART", "0") != "0" or settings.get("ICHARG", "2") != "2":
            raise ValueError("geometry_restart_requires_explicit_fresh_electronic_start")
        current = geometry.decode("utf-8")
        check = config.get("collected_geometry")
        if check is None:
            check = compare_geometry_text(original.decode("utf-8"), current, config["spec"])
        elif check["source_sha256"] != {"POSCAR": hashes["POSCAR"], "CONTCAR": source_hash}:
            raise ValueError("remote_recovery_geometry_binding_changed")
        if check["blockers"]:
            return {"status": "blocked", "blockers": check["blockers"], "geometry": check}
        # Keep the full parent digest, but stage geometry alone for non-MD restarts.
        if int(settings.get("NSW", "0")) <= 0 or int(settings.get("IBRION", "0")) != 0:
            contents["POSCAR"] = strip_poscar_velocity_block(geometry)
        # Use element groups in the VASP 5/6 header to verify licensed datasets.
        symbols = current.splitlines()[5].split()
        if any(not re.fullmatch(r"[A-Z][a-z]?", symbol) for symbol in symbols):
            raise ValueError("remote_geometry_potcar_species_header_invalid")
        child.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".chem-vasp-recover-", dir=str(child.parent)) as temp:
            scratch = Path(temp) / "inputs"
            scratch.mkdir(mode=0o700)
            identity, constraint, potential = _recover_in_workdir(
                scratch, contents, potcar, symbols, config
            )
            for item in scratch.iterdir():
                if item.name not in identity:
                    if item.is_dir() and not item.is_symlink():
                        shutil.rmtree(str(item))
                    else:
                        item.unlink()
            # GNU mv with -T avoids nesting the bundle in a concurrent destination.
            subprocess.run(["mv", "-nT", "--", str(scratch), str(child)], check=True)
            if scratch.exists():
                raise ValueError("remote_recovery_destination_conflict")
        return {
            "status": "prepared", "readback_verified": True,
            "geometry": check, "input_identity": identity,
            "source_contcar_sha256": source_hash,
            "parent_sha256": hashes, "incar_changes": changes,
            "selective_dynamics_policy": constraint, "potcar": potential,
        }
    except ImportError:
        return {"status": "blocked", "blockers": ["remote_geometry_requires_ase_and_numpy"]}
    except (ValueError, IndexError, KeyError, OSError, subprocess.SubprocessError) as exc:
        detail = str(exc)
        blocker = detail if re.fullmatch(r"[a-z][a-z0-9_:,A-Z]+", detail) else "remote_geometry_recovery_failed"
        return {"status": "blocked", "blockers": blocker.split(",")}
