"""Read-only, compact convergence evidence using the existing VASP parsers."""

from __future__ import annotations

import ast
import hashlib
import inspect
import math
import re
import time
from functools import lru_cache
from pathlib import Path
from textwrap import dedent
from typing import Any

from chem_compute_vasp.calculation_analysis import (
    compare_geometry_text,
    incar_values,
    static_mode_blockers,
    variable_cell,
)
from chem_compute_vasp.diagnostic_trends import contiguous_force_window
from chem_compute_vasp.force_metrics import (
    ForceMetrics,
    _check_projection_cell,
    _cross,
    _mobile_force_norms,
    poscar_mask_text,
)
from chem_compute_vasp.ionic_health import _adjacent, _scf_history
from chem_compute_vasp.text_output import (
    OUTCAR_ERROR_PATTERNS,
    ElectronicCycleTracker,
    IonicStopTracker,
    collect_ionic_mode,
    ionic_stop_check,
)

EVIDENCE_SCHEMA = "chem.compute.vasp.monitor-convergence.v1"


def _live_window(handle: Any, size: int) -> str:
    """Keep complete lines from a bounded suffix, excluding large band tables."""
    offset = max(0, size - 2_097_152)
    handle.seek(offset)
    data = handle.read(size - offset)
    lines = data.split(b"\n")[int(offset > 0):-1]
    selected = []
    table = False
    lattice_rows = 0
    parameter = re.compile(ForceMetrics.SEGMENT_PARAMETER.pattern.encode("ascii"))
    keep = re.compile(
        rb"Iteration\s+\d+\(|EDIFF|NELM|NIONS|TOTAL-FORCE|FORCES\s+max\s+atom|"
        rb"free  energy|BRMIX|EDDDAV|ZBRENT|VERY BAD NEWS|^\s*vasp\.",
        re.I,
    )
    for line in lines:
        # Numerical band rows cannot match a diagnostic marker. Inside force
        # and basis tables these same rows are essential for the projection.
        if not table and not lattice_rows and not line.strip(b" \t\r0123456789.+-EeDd"):
            continue
        # The basis used for selective dynamics can change during relaxation.
        if b"direct lattice vectors" in line and b"reciprocal lattice vectors" in line:
            lattice_rows = 4
        if b"TOTAL-FORCE" in line.upper():
            table = True
            separators = 0
        if table or lattice_rows or keep.search(line) or (
            b"=" in line and any(parameter.match(part) for part in line.split(b";"))
        ):
            selected.append(line)
        if lattice_rows:
            lattice_rows -= 1
        if table and line.strip().startswith(b"---"):
            separators += 1
            if separators == 2:
                table = False
    # Preserve a partial last block as partial. Never synthesize a closing separator.
    window = b"\n".join(selected) + b"\n"
    if len(window) > 131072:
        window = window[-131072:].partition(b"\n")[2]
    return window.decode("utf-8", errors="replace")


def recent_cycles(cycles):
    if not cycles.recent:
        return {}
    observed = cycles.recent
    pending = observed[-1]["scf_converged"] is None
    if pending:
        observed = observed[:-1]
    review = _scf_history(observed) if observed else {"latest_status": "unknown"}
    if pending:
        review["open_or_unconfirmed_iteration"] = cycles.recent[-1]["ionic_iteration"]
    review["scope"] = "last_20_observed_cycles"
    review["last_ionic_iteration"] = observed[-1]["ionic_iteration"] if observed else None
    return {"recent_scf": review}


def _read_convergence(
    workdir: str, patterns: list[Any], live: bool = False, *, background: bool = False,
) -> dict[str, Any]:
    """Also runs remotely with stdlib only; source parsers are embedded unchanged."""
    root = Path(workdir)
    result: dict[str, Any] = {"schema": "chem.compute.vasp.monitor-convergence.v1", "workdir": workdir, "status": "unknown"}

    def regular(name: str) -> Path:
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            raise ValueError("convergence_file_missing_or_symlink:" + name)
        return path

    def identity(path: Path) -> tuple[Any, ...]:
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    try:
        outcar = regular("OUTCAR")
        before = identity(outcar)
        with outcar.open("rb") as handle:
            handle.seek(max(0, before[2] - 8192))
            tail = handle.read().decode("utf-8", errors="replace")
        # Ordinary polling never scans the large output. Scan on a native end/convergence marker.
        if not live and not any(marker in tail for marker in ("reached required accuracy", "General timing and accounting", "Voluntary context switches")):
            if not background:
                return {**result, "status": "not_ready"}
            live = True
        texts, identities = {}, {}
        for name in ("INCAR", "POSCAR", "CONTCAR"):
            if name == "CONTCAR" and ((live and background) or not (root / name).exists()):
                continue
            path = regular(name)
            if path.stat().st_size > 65536:
                raise ValueError("convergence_structure_or_input_too_large")
            identities[name] = identity(path)
            texts[name] = path.read_text(encoding="utf-8")
        result["file_mtime"] = {name: stamp[3] / 1e9 for name, stamp in identities.items()}
        if live:
            with outcar.open("rb") as handle:
                window = _live_window(handle, before[2])
            after = identity(outcar)
            if (before[:2] != after[:2] or after[2] < before[2]
                    or (after[2] == before[2] and after != before)
                    or any(identity(regular(name)) != value for name, value in identities.items())):
                raise ValueError("progress_changed_during_read")
            if not background:
                return dict(result, status="window", input_texts=texts, window=window,
                            outcar_size=before[2], outcar_mtime=before[3] / 1e9)
        forces = ForceMetrics.from_poscar(texts["POSCAR"])
        values = incar_values(texts["INCAR"])
        if forces.lattice is not None and variable_cell(values):
            forces.require_frame_lattice = True
            forces.lattice = []
        if live:
            # Bound the reply as well as the read. A running poll is never
            # terminal convergence evidence and must not export input texts.
            run_starts = list(re.finditer(r"(?im)^[ \t]*vasp\.\d", window))
            window = window[run_starts[-1].start():] if run_starts else window
            forces.consume(window)
            cycles = ElectronicCycleTracker()
            for line in window.splitlines():
                cycles.consume_line(line)
            metrics = forces.result()
            metrics["force_history"] = metrics["force_history"][-5:]
            return dict(
                result, status="window", forces=metrics, run_headers=len(run_starts), **recent_cycles(cycles),
                force_parameters={k: values[k] for k in ("IBRION", "NSW", "EDIFFG") if k in values},
                timezone_offset_seconds=time.localtime().tm_gmtoff,
                outcar_size=before[2], outcar_mtime=before[3] / 1e9,
            )
        cycles = ElectronicCycleTracker()
        settings = {}
        ionic_stop = IonicStopTracker()
        digest = hashlib.sha256()
        compiled = [(name, re.compile(pattern, flags)) for name, pattern, flags in patterns]
        errors: set[str] = set()
        accuracy, completed = False, False
        headers = 0
        unconfirmed = 0
        started = time.monotonic()
        with outcar.open("rb") as handle:
            for raw in iter(lambda: handle.readline(1_048_577), b""):
                if len(raw) > 1_048_576 or time.monotonic() - started > 20:
                    raise ValueError("convergence_scan_limit_reached")
                digest.update(raw)
                # Numeric band tables dominate long OUTCARs. Keep every byte in the hash
                # and feed numeric rows and separators inside force blocks to ForceMetrics.
                if (forces.rows is None and forces.cell_rows is None
                        and not raw.strip(b" \t\r\n0123456789.+-EeDd")):
                    continue
                line = raw.decode("utf-8", errors="replace")
                if line.lstrip().lower().startswith("vasp."):
                    headers += 1
                    settings.clear()
                if "=" in line:
                    collect_ionic_mode(line, settings)
                if completed and cycles.ITERATION.search(line):
                    raise ValueError("new_cycle_after_termination")
                previous_cycle = cycles.cycles
                previous_confirmed = cycles.converged
                cycles.consume_line(line)
                if previous_cycle and previous_cycle != cycles.cycles and not previous_confirmed:
                    unconfirmed += 1
                forces.consume_line(line)
                ionic_stop.consume_line(line, forces)
                # Keep the latest complete steps for the same trend as a live poll.
                if len(forces.history) > 5:
                    del forces.history[:-5]
                accuracy |= "reached required accuracy" in line
                completed |= "General timing and accounting" in line or "Voluntary context switches" in line
                errors.update(name for name, pattern in compiled if pattern.search(line))
        if identity(outcar) != before or any(identity(regular(name)) != value for name, value in identities.items()):
            raise ValueError("convergence_evidence_changed_during_read")
        electronic = cycles.result()
        if cycles.cycles:
            electronic["unconfirmed_cycles"] = unconfirmed + int(not cycles.converged)
        result.update(
            status="observed", electronic=electronic, forces=forces.result(), run_headers=headers,
            **recent_cycles(cycles),
            ionic_stop=ionic_stop.result(), ionic_settings=settings,
            timezone_offset_seconds=time.localtime().tm_gmtoff,
            reached_required_accuracy=accuracy, normal_termination=completed, error_markers=sorted(errors),
            outcar_sha256=digest.hexdigest(), outcar_size=before[2], outcar_mtime=before[3] / 1e9,
            input_texts=texts,
            file_sha256={name: hashlib.sha256(text.encode()).hexdigest() for name, text in texts.items()},
        )
    except (OSError, ValueError, IndexError, UnicodeError) as exc:
        result["blocker"] = str(exc).split("\n")[0][:160]
    return result


def campaign_force_summary(outcar_tail: str, poscar: str, incar: str) -> dict[str, Any]:
    """Project bounded contiguous tables, without exporting coordinates or guessing a mask."""
    values = incar_values(incar)
    try:
        ediffg = float(values.get("EDIFFG", "").upper().replace("D", "E"))
    except ValueError:
        ediffg = None
    if ediffg is not None and not math.isfinite(ediffg):
        ediffg = None
    start = 0
    for header in re.finditer(r"(?im)^[ \t]*vasp\.\d", outcar_tail):
        start = header.start()
    window = outcar_tail[start:]
    try:
        forces = ForceMetrics.from_poscar(poscar) if poscar else ForceMetrics()
    except (ValueError, IndexError, OverflowError):
        forces = ForceMetrics()
    if forces.lattice is not None and variable_cell(values):
        # A partially free atom in a changing cell needs the actual step lattice.
        forces.require_frame_lattice = True
        forces.lattice = []
    stop = IonicStopTracker()
    cycles = ElectronicCycleTracker()
    rows: list[list[Any]] = []
    for line in window.splitlines():
        previous = forces.steps
        cycles.consume_line(line)
        forces.consume_line(line)
        stop.consume_line(line, forces)
        if forces.steps > previous:
            frame = forces.history[-1]
            ionic = frame.get("ionic_iteration")
            matched = cycles.last_iteration and cycles.last_iteration[0] == ionic
            scf = None
            if matched and cycles.recent and cycles.recent[-1]["ionic_iteration"] == ionic:
                scf = cycles.recent[-1]["scf_converged"]
            electronic = cycles.last_iteration[1] if matched and cycles.last_iteration else None
            rows.append([ionic, frame.get("active_max_force_ev_per_ang"), scf, electronic])
            del rows[:-5]
    result = forces.result()
    complete = result["latest_force_block_complete"]
    active = complete and result["active_atom_count"] and result["active_force_available"]
    has_table = "TOTAL-FORCE" in window.upper()
    # A completion marker alone cannot reconcile a contradictory final
    # mobile force or a measured adjacent energy change. Do not compare a
    # preceding iteration's table, a frozen-atom peak or a missing value.
    stop_result = stop.result()
    extra: dict[str, Any] = {}
    optimizer = forces.segment_parameters.get("IBRION", values.get("IBRION"))
    if complete and not forces.segment_pending and rows and rows[-1][0] and optimizer in ("1", "2", "3"):
        window_size = len(contiguous_force_window(forces.history[-5:]))
        extra["recent_force_cycles"] = rows[-window_size:]
        limit = forces.segment_parameters.get("NELM", values.get("NELM", ""))
        if re.fullmatch(r"[1-9][0-9]{0,8}", limit):
            extra["cycle_nelm"] = int(limit)
            extra["cycle_nelm_source"] = "OUTCAR" if "NELM" in forces.segment_parameters else "INCAR"
    executed = forces.segment_parameters.get("EDIFFG")
    if executed is not None:
        try:
            value = float(executed.upper().replace("D", "E"))
            if math.isfinite(value):
                extra["executed_ediffg"] = value
        except ValueError:
            pass
    threshold = extra.get("executed_ediffg", ediffg)
    if (has_table and threshold and "reached required accuracy" in window.lower()
            and (not complete or not stop_result["final_accuracy"])):
        extra["ionic_stop_conflict"] = "final_ionic_force_table_missing"
    elif complete and stop_result["final_accuracy"] and threshold:
        delta = stop_result["absolute_energy_change_ev"]
        if threshold > 0 and delta is not None:
            extra["absolute_ionic_energy_change_ev"] = delta
        if (threshold < 0 and active) or (threshold > 0 and delta is not None):
            issues = ionic_stop_check(threshold, stop_result, result)["blockers"]
            if issues:
                extra["ionic_stop_conflict"] = issues[0]
    return {
        **extra,
        "ediffg": ediffg,
        "max_force_ev_per_ang": result["max_force_ev_per_ang"] if complete or not has_table else None,
        "max_force_atom_1based": result["max_force_atom_1based"] if complete else None,
        "active_max_force_ev_per_ang": result["active_max_force_ev_per_ang"] if active else None,
        "active_max_force_atom_1based": result["active_max_force_atom_1based"] if active else None,
        "latest_force_block_complete": complete,
    }


_FORCE_PARSERS = (
    ForceMetrics, _cross, _check_projection_cell, _mobile_force_norms, poscar_mask_text,
    incar_values, variable_cell,
)


@lru_cache(maxsize=2)
def _cluster_parser_source(*parsers: Any) -> str:
    """Reuse the local parsers on cluster Python 3.6+ without extra packages."""
    class ClusterSource(ast.NodeTransformer):
        def visit_FunctionDef(self, node: Any) -> Any:
            self.generic_visit(node)
            node.returns = None
            return node

        def visit_arg(self, node: Any) -> Any:
            node.annotation = None
            return node

        def visit_AnnAssign(self, node: Any) -> Any:
            return ast.copy_location(
                ast.Assign(targets=[node.target], value=node.value)
                if node.value is not None else ast.Pass(), node,
            )

        def visit_Call(self, node: Any) -> Any:
            self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "zip":
                node.func.id = "_monitor_zip"
            elif (isinstance(node.func, ast.Attribute) and node.func.attr == "hypot"
                  and isinstance(node.func.value, ast.Name) and node.func.value.id == "math"):
                node.func = ast.Name(id="_monitor_hypot", ctx=ast.Load())
            return node

    source = "\n".join(inspect.getsource(parser) for parser in parsers)
    source = ast.unparse(ast.fix_missing_locations(ClusterSource().visit(ast.parse(source))))
    return "\n".join([
        "import hashlib, json, math, re, sys, time",
        "from pathlib import Path",
        "from itertools import zip_longest",
        dedent("""\
        def _monitor_zip(*iterables, strict=False):
            if not strict:
                yield from zip(*iterables)
                return
            missing = object()
            for row in zip_longest(*iterables, fillvalue=missing):
                if any(value is missing for value in row):
                    raise ValueError('zip() arguments have different lengths')
                yield row

        def _monitor_hypot(*values):
            norm = 0.0
            for value in values:
                norm = math.hypot(norm, value)
            return norm
        """),
        source,
    ])


def remote_campaign_force_source() -> str:
    return _cluster_parser_source(
        *_FORCE_PARSERS, ElectronicCycleTracker, IonicStopTracker, ionic_stop_check,
        contiguous_force_window, campaign_force_summary,
    )


def remote_convergence_program() -> str:
    source = _cluster_parser_source(
        *_FORCE_PARSERS, ElectronicCycleTracker, IonicStopTracker,
        contiguous_force_window, _adjacent, _scf_history, recent_cycles,
        collect_ionic_mode, _live_window, _read_convergence,
    )
    patterns = [(name, pattern.pattern, pattern.flags) for name, pattern in OUTCAR_ERROR_PATTERNS]
    return "\n".join([
        source,
        f"print(json.dumps(_read_convergence(sys.argv[1], {patterns!r}, sys.argv[2:]==['live'], "
        "background=sys.argv[2:]==['background']), separators=(',', ':')))",
    ])


def assess_monitor_convergence(evidence: dict[str, Any], *, identity: dict[str, Any] | None = None, require_identity: bool = False) -> dict[str, Any]:
    """A monitoring qualification, distinct from the full result/claim assessment."""
    result: dict[str, Any] = {"status": "unknown", "scope": "monitoring_convergence", "blockers": []}
    if evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("status") != "observed":
        return {**result, "blockers": [evidence.get("blocker") or "convergence_evidence_unavailable"]}
    result["outcar_sha256"] = evidence.get("outcar_sha256")
    try:
        texts = evidence["input_texts"]
        values = incar_values(texts["INCAR"])
        ibrion = int(values.get("IBRION", "-1"))
        nsw = int(values.get("NSW", "0"))
        ediff = float(values.get("EDIFF", "0"))
        if not math.isfinite(ediff) or ediff <= 0:
            raise ValueError("explicit_ediff_required")
        electronic = evidence["electronic"]
        blockers = result["blockers"]
        if evidence.get("run_headers", 0) > 1:
            blockers.append("multiple_outcar_runs")
        if not electronic.get("cycles") or not electronic.get("last_cycle_converged"):
            blockers.append("final_electronic_cycle_not_converged")
        if not electronic.get("all_cycles_converged"):
            blockers.append("electronic_cycles_not_all_converged")
        if evidence.get("error_markers"):
            blockers.append("vasp_error_markers_present")
        static = nsw == 0 or ibrion == -1
        if int(values.get("IMAGES", "0")) or (not static and ibrion not in {1, 2, 3}):
            raise ValueError("task_family_requires_separate_qualification")
        result["stage"] = "static" if static else "relax"
        if static:
            # Full, stable final-cycle EDIFF evidence is required even before the timing footer.
            result["normal_termination"] = evidence.get("normal_termination", False)
            blockers.extend(static_mode_blockers(evidence.get("ionic_settings") or {}, "outcar"))
            if electronic.get("cycles", 0) > 1:
                blockers.append("static_outcar_step_count_mismatch")
            if texts.get("CONTCAR"):
                geometry = compare_geometry_text(texts["POSCAR"], texts["CONTCAR"], {}, fixed_geometry=True)
                blockers.extend(geometry["blockers"])
        else:
            ediffg = float(values.get("EDIFFG", "0"))
            if not math.isfinite(ediffg) or ediffg == 0:
                raise ValueError("explicit_nonzero_ediffg_required")
            mask = poscar_mask_text(texts["POSCAR"], project_lattice=True)
            if not any(any(row) for row in mask):
                blockers.append("no_active_degrees_of_freedom")
            check = ionic_stop_check(ediffg, evidence.get("ionic_stop", {}), evidence["forces"])
            if evidence["forces"].get("complete_force_blocks", 0) > electronic.get("cycles", 0):
                blockers.append("final_force_electronic_cycle_unverified")
            blockers.extend(check.pop("blockers"))
            geometry = compare_geometry_text(
                texts["POSCAR"], texts["CONTCAR"], {}, allow_cell_change=variable_cell(values)
            )
            blockers.extend(geometry["blockers"])
            result.update(check)
        if require_identity and (identity or {}).get("status") != "intact_observed":
            blockers.append("scientific_identity_not_confirmed")
        result["status"] = "converged" if not blockers else "not_converged"
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        result["blockers"].append(str(exc).split("\n")[0][:160])
    return result
