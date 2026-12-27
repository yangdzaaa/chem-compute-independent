"""Shared native input checks and batch rendering for project use."""

from __future__ import annotations

import math
import re
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict, quote_linux

from chem_compute_gaussian import toolkit


def _memory_mb(value: str) -> int | float:
    match = re.fullmatch(r"(\d+)([KMGT])B?", value.strip(), re.I)
    if not match:
        return 0
    amount, unit = int(match[1]), match[2].upper()
    return amount / 1024 if unit == "K" else amount * {"M": 1, "G": 1024, "T": 1048576}[unit]


def slurm_memory(value: str) -> str:
    """Preserve K units. Truncating a positive request to 0M asks for all memory."""
    mb = _memory_mb(value)
    if not mb:
        raise ValueError("explicit_memory_required")
    normalized = value.strip().upper().removesuffix("B")
    return normalized if normalized.endswith("K") else f"{mb}M"


def _input_checks(
    text: str, resources: JsonDict, *, allow_checkpoint_input: bool = False,
    previous_checkpoint: str | None = None,
) -> tuple[JsonDict, list[str], list[str]]:
    audit = toolkit.audit_input_text({"text": text})
    blockers = list(audit.get("blockers") or [])
    sections = toolkit.LINK1_SEPARATOR.split(text)
    if len(sections) > 1 and allow_checkpoint_input:
        # Each job has its own Link 0 namespace. A checkpoint created in an
        # earlier step of this file can be read without an external %oldchk.
        checkpoints = []
        steps = []
        previous = None
        for index, section in enumerate(sections):
            step, issues, names = _input_checks(
                section, resources, allow_checkpoint_input=True, previous_checkpoint=previous,
            )
            if re.search(r"(?im)^[ \t]*%oldchk\b", section):
                issues.append("gaussian_link1_external_checkpoint_requires_specialized_path")
            if len(step["route_lines"]) != 1:
                issues.append("gaussian_link1_requires_one_route_per_step")
            blockers.extend(issues)
            previous = names[0] if names else None
            checkpoints.extend(names)
            steps.append(dict(index=index, checkpoint=previous, blockers=issues))
        audit["link1_steps"] = steps
        audit["blockers"] = list(dict.fromkeys(blockers))
        audit["status"] = "BLOCK" if blockers else "ok"
        return audit, audit["blockers"], list(dict.fromkeys(checkpoints))
    directives: dict[str, str] = {}
    for line in text.splitlines():
        if line.strip().startswith("%"):
            match = re.fullmatch(r"\s*%([A-Za-z0-9_]+)\s*=\s*(.+?)\s*", line)
            if not match or match[1].lower() in directives:
                blockers.append("invalid_or_duplicate_link0")
            else:
                directives[match[1].lower()] = match[2]
    supported = {"nprocshared", "mem", "chk"}
    if allow_checkpoint_input:
        supported.add("oldchk")
    if set(directives) - supported:
        blockers.append("project_unsupported_link0_use_specialized_path")
    if directives.get("nprocshared") != str(resources["ntasks"]):
        blockers.append("link0_cpu_mismatch")
    if not re.fullmatch(r"\d+[KMGT]B", directives.get("mem", ""), re.I):
        blockers.append("gaussian_memory_requires_byte_unit")
    if not _memory_mb(directives.get("mem", "")) or _memory_mb(directives["mem"]) != _memory_mb(
        str(resources["mem"])
    ):
        blockers.append("link0_memory_mismatch")
    checkpoint = directives.get("chk")
    if checkpoint and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.chk", checkpoint, re.I):
        blockers.append("checkpoint_must_be_task_local_basename")
    lines = text.splitlines()
    route: list[str] = []
    end = len(lines)
    for index, line in enumerate(lines):
        if line.strip().startswith("#") or route:
            if not line.strip():
                end = index
                break
            route.append(line)
    route_text = " ".join(route)
    if len(audit["route_lines"]) == 1:
        from .log_metadata import _route_metadata

        audit["route_metadata"] = _route_metadata(audit["route_lines"][0])
    if re.search(r"\bqst[23]\b", route_text, re.I):
        qst = toolkit.audit_input_text({"text": text}, kind="qst_atom_order")
        blockers.extend(reason for reason in qst["blockers"] if reason not in blockers)
    inherited_geometry = toolkit.checkpoint_geometry_mode(route_text)
    guess_read = bool(re.search(r"\bguess\s*=\s*\(?\s*read\b", route_text, re.I))
    if (
        re.search(r"--link1--|\bexternal\s*=", text, re.I)
        or any(line.strip().startswith("@") for line in lines)
        or ((inherited_geometry or guess_read) and not allow_checkpoint_input)
    ):
        blockers.append("project_external_or_restart_input_requires_specialized_path")
    if re.search(r"\boutput\b", route_text, re.I):
        blockers.append("project_explicit_output_requires_specialized_path")
    if allow_checkpoint_input and "oldchk" in directives and not (inherited_geometry or guess_read):
        blockers.append("gaussian_oldchk_without_explicit_checkpoint_inheritance")
    if allow_checkpoint_input and (inherited_geometry or guess_read):
        old = directives.get("oldchk")
        if previous_checkpoint is not None and checkpoint != previous_checkpoint:
            blockers.append("gaussian_link1_checkpoint_not_produced_by_previous_step")
        if previous_checkpoint is None and (not old or not toolkit.checkpoint_basename(old)):
            blockers.append("gaussian_checkpoint_input_requires_task_local_oldchk")
        if not checkpoint or not toolkit.checkpoint_basename(checkpoint):
            blockers.append("gaussian_checkpoint_input_requires_task_local_chk")
        if old and checkpoint and old.casefold() == checkpoint.casefold():
            blockers.append("checkpoint_must_differ_from_old_checkpoint")
        audit["checkpoint_state_evidence"] = "requires_output_verification"
        if inherited_geometry:
            payload = "\n".join(lines[end:]).strip()
            if inherited_geometry == "allcheck":
                if payload:
                    blockers.append("geom_allcheck_requires_empty_molecule_section")
            elif not re.fullmatch(r".+?\n[ \t]*\n[ \t]*[+-]?\d+[ \t]+[1-9]\d*", payload, re.S):
                blockers.append("geom_check_requires_title_charge_and_multiplicity")
            return audit, blockers, [checkpoint] if checkpoint else []
    charge_index = toolkit.cartesian_charge_index(lines)
    geometry: list[str] = []
    if charge_index is not None:
        charge, multiplicity = map(int, lines[charge_index].split())
        if multiplicity < 1:
            blockers.append("invalid_multiplicity")
        for line in lines[charge_index + 1 :]:
            if not line.strip():
                break
            geometry.append(line)
    if (
        not geometry
        or toolkit.gaussian_cartesian_atom_count(text) != len(geometry)
        or any(
            len(line.split()) != 4
            or not all(toolkit.token_is_float(token) for token in line.split()[1:])
            for line in geometry
        )
    ):
        blockers.append("project_explicit_cartesian_geometry_required")
    elif charge_index is not None:
        from ase.data import atomic_numbers, chemical_symbols

        audit.update(charge=charge, multiplicity=multiplicity)
        rows = [line.split() for line in geometry]
        if not all(math.isfinite(float(value)) for row in rows for value in row[1:]):
            blockers.append("gaussian_nonfinite_coordinate")
        # Plain Cartesian labels include X (dummy) and Bq (ghost), neither
        # of which supplies nuclear charge. Do not infer checkpoint geometry.
        elements = [row[0].capitalize() for row in rows if row[0].lower() not in {"x", "bq"}]
        numbers = [int(symbol) if symbol.isdigit() else atomic_numbers.get(symbol, 0) for symbol in elements]
        if any(not 0 < number < len(chemical_symbols) for number in numbers):
            blockers.append("gaussian_unknown_element")
        elif elements and multiplicity > 0:
            electrons = sum(numbers) - charge
            unpaired = multiplicity - 1
            if electrons < unpaired or (electrons - unpaired) % 2:
                blockers.append("charge_multiplicity_electron_parity_mismatch")
    if any(
        len(line.split()) == 4 and toolkit.token_is_int(line.split()[1])
        for line in geometry
    ):
        blockers.append("gaussian_cartesian_first_coordinate_requires_float")
        audit["geometry_hint"] = (
            "Gaussian can interpret an integer first coordinate as a freeze flag. "
            "Use an explicit floating-point coordinate such as 0.0 or 1e-3; the input was not rewritten."
        )
    if "gaussian_cartesian_trailing_coordinate_requires_float" in audit.get("warnings", []):
        blockers.append("gaussian_cartesian_trailing_coordinate_requires_float")
        audit["geometry_hint"] = "Use explicit real numbers for all three Cartesian coordinates. Input unchanged."
    return audit, blockers, [checkpoint] if checkpoint else []


def render_gaussian_batch_sbatch(
    *,
    task_name: str,
    input_file: str,
    partition: str | None,
    node: str | None,
    cpus: int,
    mem: str,
    scratch_root: str,
    exclusive: bool = True,
    walltime: str | None = None,
    job_name: str | None = None,
) -> str:
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name or task_name}",
        f"#SBATCH --partition={partition}" if partition else None,
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem}" if mem and mem != "0" else None,
        "#SBATCH --exclusive" if exclusive else None,
        f"#SBATCH --time={walltime}" if walltime else None,
        f"#SBATCH --nodelist={node}" if node else None,
        f"#SBATCH --output={task_name}.%j.out",
        f"#SBATCH --error={task_name}.%j.err",
        "",
        "set -euo pipefail",
        f"export GAUSS_SCRDIR={quote_linux(scratch_root)}/$SLURM_JOB_ID",
        'mkdir -p "$GAUSS_SCRDIR"',
        f"g16 < {quote_linux(input_file)} > {quote_linux(Path(input_file).stem + '.log')}",
    ]
    return "\n".join(line for line in lines if line is not None) + "\n"
