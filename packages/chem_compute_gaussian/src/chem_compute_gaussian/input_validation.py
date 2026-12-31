"""Shared native input checks and batch rendering for project use."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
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


def _general_basis_cards(route: str) -> tuple[str, set[str]]:
    visible = toolkit.route_keywords(route)
    kind = "genecp" if re.search(r"(?i)\bgenecp\b", visible) else "opt"
    gen = bool(re.search(r"(?i)\bgen\b", visible))
    required = (
        {"basis_block", "ecp_block"} if kind == "genecp" else {"basis_block"} if gen else set()
    )
    if gen and re.search(r"(?i)\bpseudo\s*=?\s*(?:\(\s*)?read\b", visible):
        required.add("ecp_block")
    return kind, required


def conformer_template(
    content: bytes,
    settings: JsonDict,
) -> tuple[Callable[[JsonDict, JsonDict], str], JsonDict]:
    """Reuse one audited Cartesian container; no dependence on a parent checkpoint."""
    from chem_compute_core.molecular_candidates import deck_positions, verify_template_graph

    from .workbench_adapter import GaussianWorkbenchAdapter

    text = content.decode("utf-8")
    path = settings["template_source"]["path"]
    adapter = GaussianWorkbenchAdapter()
    geometry = adapter.read_structure(path, content)
    meta = geometry["metadata"]
    route = toolkit.route_keywords(meta["route"])
    if (
        geometry["blockers"]
        or meta["link1_count"]
        or toolkit.reads_checkpoint_guess(route)
        or re.search(
            r"(?i)\b(?:chkbas(?:is)?|restart|allcheck|check|checkpoint|readfc|rcfc)\b", route
        )
    ):
        raise ValueError("gaussian_template_requires_self_contained_cartesian_job")
    fields = {
        field["key"].casefold(): field["value"]
        for field in adapter.read_parameters(path, content)["fields"]
    }
    cores = fields.get("%nprocshared", "")
    if not re.fullmatch("[1-9][0-9]*", cores) or not fields.get("%mem"):
        raise ValueError("gaussian_template_explicit_resources_required")
    resources = {"ntasks": int(cores), "mem": fields["%mem"]}
    _, blockers, names = _input_checks(text, resources)
    if blockers:
        raise ValueError(",".join(blockers))
    if any(meta[key] != settings[key] for key in ("charge", "multiplicity")):
        raise ValueError("gaussian_template_electronic_state_mismatch")
    verify_template_graph(zip(geometry["symbols"], geometry["positions"], strict=True), settings)

    lines = text.splitlines(keepends=True)
    charge = toolkit.cartesian_charge_index(lines)
    if charge is None:
        raise ValueError("gaussian_template_title_required")
    # Missing trailing sections must not turn an interrupted template into a
    # whole batch of incomplete inputs. Native card contents still need review.
    rest = "".join(lines[charge + len(geometry["symbols"]) + 1 :]).strip()
    sections = re.split(r"\n[ \t\r]*\n", rest) if rest else []
    _, required = _general_basis_cards(route)
    basis = next(
        (i for i, group in enumerate(sections) if group.rstrip().endswith(("****", "++++"))), None
    )
    if required and (basis is None or ("ecp_block" in required and basis + 1 >= len(sections))):
        raise ValueError("gaussian_template_general_basis_cards_missing")
    if re.search(r"(?i)\bmodredundant\b", route) and (not sections or basis == 0):
        raise ValueError("gaussian_template_modredundant_section_missing")

    # Preserve the user's title, changing only our standalone machine label.
    last = charge - 1
    while last >= 0 and not lines[last].strip():
        last -= 1
    first = last
    while first > 0 and lines[first - 1].strip():
        first -= 1
    tags = [
        idx for idx in range(first, last + 1) if re.fullmatch("[a-f0-9]{64}", lines[idx].strip())
    ]
    if len(tags) > 1:
        raise ValueError("gaussian_template_multiple_candidate_tags")
    checkpoint = names[0] if names else None
    newline = "\r\n" if "\r\n" in text else "\n"

    def render(candidate: JsonDict, _: JsonDict) -> str:
        proposed = {**geometry, "positions": deck_positions(candidate)}
        generated = (
            adapter.write_structure(path, content, proposed).decode().splitlines(keepends=True)
        )
        tag = candidate["candidate_id"] + newline
        if tags:
            generated[tags[0]] = tag
        else:
            generated.insert(last + 1, tag)
        output = "".join(generated)
        if checkpoint:
            name = candidate["checkpoint_output"]
            if not toolkit.checkpoint_basename(name) or name.casefold() == checkpoint.casefold():
                raise ValueError("gaussian_template_new_checkpoint_required")
            output = re.sub(
                r"(?im)^([ \t]*%chk[ \t]*=[ \t]*)\S+",
                lambda match: match[1] + name,
                output,
                count=1,
            )
        _, issues, actual = _input_checks(output, resources)
        if issues or actual != ([candidate["checkpoint_output"]] if checkpoint else []):
            raise ValueError("gaussian_template_generated_input_check_failed")
        return output

    return render, {
        "route": meta["route"],
        "input_length_unit": meta["source_length_unit"],
        "charge": meta["charge"],
        "multiplicity": meta["multiplicity"],
        "template_checkpoint": checkpoint,
        "nprocshared": int(cores),
        "memory": fields["%mem"],
        "extra_sections_sha256": meta["extra_sections_sha256"],
    }


def conformer_input(candidate: JsonDict, settings: JsonDict) -> str:
    """Render only explicit candidate choices, never the generic template defaults."""
    route = settings.get("route")
    if not isinstance(route, str) or not route.strip():
        raise ValueError("explicit_gaussian_candidate_route_required")
    cores, memory = settings.get("nprocshared"), settings.get("memory")
    if isinstance(cores, str) and re.fullmatch(r"[0-9]+", cores):
        cores = int(cores)
    if (
        type(cores) is not int
        or cores < 1
        or not isinstance(memory, str)
        or not re.fullmatch(r"[0-9]+[KMGT]B", memory.strip(), re.I)
        or not _memory_mb(memory)
    ):
        raise ValueError("positive_gaussian_cores_and_memory_bytes_required")
    checkpoint = candidate.get("checkpoint_output")
    if checkpoint is not None and not toolkit.checkpoint_basename(checkpoint):
        raise ValueError("checkpoint_must_be_task_local_basename")
    freeze = toolkit.candidate_freeze_block(route, candidate.get("frozen_coordinates"))

    # The native Gen / GenECP sections stay in deck order. Do not guess how
    # to rewrite centre-specific basis sets from source-file atom numbers.
    kind, required = _general_basis_cards(route)
    if required != settings.keys() & {"basis_block", "ecp_block"}:
        raise ValueError("candidate_general_basis_cards_must_match_route")
    cards = {}
    for key in sorted(required):
        value = settings[key]
        if (
            not isinstance(value, str)
            or not value.strip()
            or toolkit.LINK1_SEPARATOR.search(value)
            or any(
                not line.strip() or line.lstrip().startswith(("@", "%", "#"))
                for line in value.strip().splitlines()
            )
        ):
            raise ValueError("self_contained_gaussian_card_required:" + key)
        cards[key] = value.strip()
    if required and not cards["basis_block"].endswith(("****", "++++")):
        raise ValueError("candidate_general_basis_terminator_required")

    text = toolkit.render_gaussian_input(
        kind,
        {
            **candidate,
            **cards,
            "title": candidate["candidate_id"],
            "checkpoint": checkpoint,
            "modredundant": freeze,
            "route": route,
            "nprocshared": cores,
            "memory": memory,
        },
    ).text
    if required:
        _, blockers, _ = _input_checks(text, {"ntasks": cores, "mem": memory})
        if blockers:
            raise ValueError(",".join(blockers))
    return text


def _input_checks(
    text: str, resources: JsonDict, *, allow_checkpoint_input: bool = False,
    previous_checkpoint: str | None = None,
) -> tuple[JsonDict, list[str], list[str]]:
    sections = toolkit.LINK1_SEPARATOR.split(text)
    kind = "link1" if len(sections) > 1 and allow_checkpoint_input else "input"
    audit = toolkit.audit_input_text({"text": text}, kind=kind)
    blockers = list(audit.get("blockers") or [])
    if len(sections) > 1 and allow_checkpoint_input:
        # Each job has its own Link 0 namespace. A checkpoint created in an
        # earlier step of this file can be read without an external %oldchk.
        checkpoints = []
        steps = []
        previous = None
        for index, section in enumerate(sections):
            _, issues, names = _input_checks(
                section, resources, allow_checkpoint_input=True, previous_checkpoint=previous,
            )
            issues = list(dict.fromkeys([*issues, *audit["link1_steps"][index]["blockers"]]))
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
    route_text = toolkit.route_keywords("\n".join(route))
    if len(audit["route_lines"]) == 1:
        from .log_metadata import _route_metadata

        audit["route_metadata"] = _route_metadata(audit["route_lines"][0])
    if re.search(r"\bqst[23]\b", route_text, re.I):
        qst = toolkit.audit_input_text({"text": text}, kind="qst_atom_order")
        blockers.extend(reason for reason in qst["blockers"] if reason not in blockers)
    if "gaussian_conflicting_checkpoint_geometry" in blockers:
        return audit, blockers, []
    inherited_geometry = toolkit.checkpoint_geometry_mode(route_text)
    guess_read = toolkit.reads_checkpoint_guess(route_text)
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
            blockers.extend(toolkit.checkpoint_payload_blockers(inherited_geometry, "\n".join(lines[end:])))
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
