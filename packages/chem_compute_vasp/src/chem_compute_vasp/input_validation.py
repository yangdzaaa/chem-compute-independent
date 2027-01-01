"""Shared native input checks and batch rendering for project use."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict, quote_linux

from chem_compute_vasp.text_output import collect_outcar_error_markers, detect_nelm_reached


def ldau_species_settings(tags: Mapping[str, str], poscar: JsonDict) -> JsonDict | None:
    """Map declared DFT+U arrays by ordered POSCAR block, not distinct element."""
    if tags.get("LDAU", "").strip(".").upper() not in {"TRUE", "T", "1", "YES"}:
        return None
    symbols, counts = poscar["symbols"], poscar["counts"]
    blocks: list[JsonDict] = []
    first = 1
    spinor = any(tags.get(key, "").strip(".").upper() in {"TRUE", "T", "1", "YES"}
                 for key in ("LNONCOLLINEAR", "LSORBIT"))
    components = 3 if spinor else 1
    for index, (symbol, count) in enumerate(zip(symbols, counts, strict=True), 1):
        last = first + count - 1
        row = {"block_1based": index, "symbol": symbol, "atoms_1based": [first, last]}
        if "MAGMOM" in tags:
            row["magmom_components_1based"] = [(first - 1) * components + 1, last * components]
        blocks.append(row)
        first = last + 1

    for key in ("LDAUL", "LDAUU", "LDAUJ"):
        if key not in tags:
            continue  # Do not assert defaults for an unspecified array.
        offset = 0
        for token in tags[key].split():
            prefix, sep, raw = token.rpartition("*")
            if ((sep and not re.fullmatch(r"[0-9]{1,10}", prefix))
                    or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EdDe][+-]?\d+)?", raw)):
                raise ValueError(f"invalid_species_value:{key}")
            repeat = int(prefix or "1")
            value = float(raw.upper().replace("D", "E"))
            if not math.isfinite(value) or repeat < 1:
                raise ValueError(f"invalid_species_value:{key}")
            if repeat > len(blocks) - offset:
                raise ValueError(f"species_block_count_mismatch:{key}")
            for block in blocks[offset:offset + repeat]:
                block[key] = value
            offset += repeat
        if offset != len(blocks):
            raise ValueError(f"species_block_count_mismatch:{key}")
    return {"basis": "POSCAR", "blocks": blocks,
            **{k: tags[k] for k in ("LDAUTYPE", "MAGMOM") if k in tags}}


def valid_stack_limit(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(re.fullmatch(r"unlimited|[1-9][0-9]{0,8}", value)))


def launch_limits(stack_limit: str | None, executable: str, launcher: str = "srun") -> str:
    """Change only the soft limit. Native VASP prints the actual version on startup."""
    if not valid_stack_limit(stack_limit):
        raise ValueError("stack_limit_invalid")
    setup = ""
    if stack_limit:
        setup = f"ulimit -S -s {stack_limit} || {{ echo vasp_stack_limit_failed >&2; exit 97; }}\n"
    return (
        setup + 'printf "CHEM_LIMITS stack_kib=%s threads=%s binary=%s\\n" '
        f'"$(ulimit -s)" "$OMP_NUM_THREADS" "$(command -v {quote_linux(executable)})" >&2\n'
        f'chem_binary=$(command -v {quote_linux(executable)} || true)\n'
        f'chem_launcher={quote_linux(launcher)}\n'
        + _FINGERPRINT
    )


# A single probe per allocation. Optional utilities must not change the job exit status.
_FINGERPRINT = r"""
(
  set +e
  export LC_ALL=C
  fp() { printf 'CHEM_FP %s=%.256s\n' "$1" "$2"; }
  fp node "$(hostname)"
  fp cpu "$(awk -F ': ' '/model name/{print $2;exit}' /proc/cpuinfo)"
  fp memory_kib "$(ulimit -v)"
  fp slurm_mem_node_mb "${SLURM_MEM_PER_NODE:-unknown}"
  fp slurm_mem_cpu_mb "${SLURM_MEM_PER_CPU:-unknown}"
  fp launcher "$(command -v "$chem_launcher")"
  fp launcher_version "$(timeout 4 "$chem_launcher" --version | head -1)"
  fp binary_sha256 "$(sha256sum -- "$chem_binary" | cut -d' ' -f1)"
  fp script_sha256 "$(sha256sum -- "$0" | cut -d' ' -f1)"
  fp compiler "$(readelf -p .comment "$chem_binary" | grep ']' | head -1)"
  fp input_sha256 "$(sha256sum -- INCAR POSCAR POTCAR KPOINTS [0-9][0-9]/POSCAR | sha256sum | cut -d' ' -f1)"
  awk -F'[=;!#]' '{gsub(/[ \t]/,""); if(toupper($1)~/^(NPAR|NCORE|KPAR|IMAGES|LSCALAPACK)$/) print "CHEM_FP " toupper($1) "=" $2}' INCAR
  timeout 5 ldd "$chem_binary" | awk '/lib(mpi|mkl|blas|lapack|scalapack|openblas|iomp|gomp)/ && ++n<=24 {print "CHEM_FP library=" $1 " " $3}'
  true
) >&2 2>/dev/null
"""


def launch_fingerprint(text: str) -> dict:
    fields = {}
    for key, pattern in {
        "vasp_version": r"^\s*vasp\.([0-9.]+)",
        "stack_limit": r"^CHEM_LIMITS stack_kib=(unlimited|\d+)",
        "threads": r"^CHEM_LIMITS .* threads=(\d+)",
        "ranks_per_image": r"^\s*each image running on\s+(\d+) cores",
        "ranks": r"^\s*running\s+(\d+) mpi-ranks",
        "ranks_per_band": r"^\s*distr:\s+one band on\s+(\d+) cores",
        "ranks_per_kpoint": r"^\s*distrk:\s+each k-point on\s+(\d+) cores",
    }.items():
        if match := re.search(pattern, text, re.M):
            fields[key] = match[1]
    for name, value in re.findall(r"(?m)^CHEM_FP (\w+)=([^\r\n]{1,320})$", text):
        if name == "library":
            fields.setdefault(name, set()).add(value)
        elif name in {"node", "cpu", "memory_kib", "slurm_mem_node_mb", "slurm_mem_cpu_mb", "launcher",
                      "launcher_version", "compiler", "NPAR", "NCORE", "KPAR", "IMAGES", "LSCALAPACK"}:
            fields[name] = value.strip()
        elif name in {"binary_sha256", "script_sha256", "input_sha256"} and re.fullmatch("[a-f0-9]{64}", value):
            fields[name] = value
    if "library" in fields:
        fields["library"] = sorted(fields["library"])
    return fields


def build_vasp_submit_runtime(
    arguments: JsonDict, node_strategy: JsonDict, *, family: str
) -> JsonDict:
    resources = dict(arguments.get("resources") or {})
    policy = vasp_submit_resource_policy(family)
    cpus = positive_int(node_strategy.get("cpus"), default=32)
    return {
        "nodes": positive_int(resources.get("nodes"), default=int(policy["default_nodes"])),
        "ntasks": positive_int(resources.get("ntasks") or resources.get("cores"), default=cpus),
        "walltime": str(resources.get("walltime") or policy["default_walltime"]),
        "resource_policy": policy,
    }

def render_vasp_slurm_script(
    *,
    workdir: str,
    job_name: str,
    partition: str,
    node: str,
    runtime: JsonDict,
    module: str,
    executable: str,
    require_kspacing: bool = False,
) -> str:
    return "\n".join(
        [
            "#!/usr/bin/env bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --partition={partition}",
            f"#SBATCH --nodes={runtime['nodes']}",
            f"#SBATCH --ntasks={runtime['ntasks']}",
            f"#SBATCH --nodelist={node}",
            f"#SBATCH --chdir={workdir}",
            f"#SBATCH --time={runtime['walltime']}",
            "set -euo pipefail",
            f"cd {quote_linux(workdir)}",
            "test -s INCAR",
            "test -s POSCAR",
            ("if [[ -e KPOINTS || -L KPOINTS ]]; then "
             "echo incar_kspacing_requires_absent_kpoints >&2; exit 96; fi")
            if require_kspacing else "test -s KPOINTS",
            "test -s POTCAR",
            f"module load {module}",
            'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
            f"srun {executable}",
            # A misconfigured MPI launch can start several singletons in one directory.
            # VASP may exit zero even when their writes to OUTCAR are interleaved.
            'if [[ -f OUTCAR && ! -L OUTCAR && ${SLURM_NTASKS:-} =~ ^[1-9][0-9]*$ ]]; then',
            '  for ((i=0; i<16; i++)); do',
            '    read -r label observed unit _ || break',
            '    if [[ $label == running && $unit == mpi-ranks* && $observed =~ ^[0-9]+$ ]]; then',
            '      if [[ $observed != "$SLURM_NTASKS" ]]; then',
            '        echo "vasp_mpi_rank_mismatch expected=$SLURM_NTASKS observed=$observed" >&2',
            '        exit 97',
            '      fi',
            '      break',
            '    fi',
            '  done < OUTCAR',
            'fi',
            "",
        ]
    )

def parse_potcar_metadata(path: Path) -> JsonDict:
    if not path.exists() or not path.is_file():
        return {
            "byte_size": None,
            "sha256": None,
            "symbols": [],
            "entry_count": 0,
            "dataset_end_count": 0,
            "potential_family": None,
            "potential_mapping": None,
            "family_source": "unknown",
            "mapping_source": "unknown",
        }
    return parse_potcar_metadata_bytes(path.read_bytes())

def parse_potcar_metadata_bytes(raw: bytes) -> JsonDict:
    text = raw.decode("latin-1")
    symbols = [
        match.group(1) for match in re.finditer(r"VRHFIN\s*=\s*([A-Za-z][A-Za-z]?)\s*:", text)
    ]
    titles = re.findall(
        r"(?m)^\s*TITEL\s*=\s*(PAW(?:_[A-Z0-9]+)*)\s+([A-Za-z][A-Za-z0-9_]*)\b",
        text,
    )
    dataset_end_count = len(re.findall(r"(?im)^\s*End of Dataset\s*$", text))
    if not symbols and titles:
        for _, name in titles:
            match = re.match(r"[A-Za-z]+", name)
            if match is not None:
                symbols.append(match.group(0))
    families = sorted({family.upper() for family, _ in titles})
    family = families[0] if len(families) == 1 else None
    mapping = None
    if titles and len(titles) == len(symbols):
        mapping = [
            {"element": symbol, "potential": title[1]}
            for symbol, title in zip(symbols, titles)  # noqa: B905
        ]
    return {
        "byte_size": len(raw),
        "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(),
        "symbols": symbols,
        "entry_count": len(symbols),
        "dataset_end_count": dataset_end_count,
        "potential_family": family,
        "potential_mapping": mapping,
        "family_source": "potcar_title" if family else "unknown",
        "mapping_source": "potcar_title" if mapping else "unknown",
    }


def potcar_dataset_identities(raw: bytes) -> list[JsonDict]:
    """Return ordered PAW data identities and valence without exposing potential contents."""
    datasets = []
    start = 0
    for terminator in re.finditer(rb"(?im)^[ \t]*End of Dataset[ \t\r]*$", raw):
        block = raw[start:terminator.end()].strip()
        start = terminator.end()
        metadata = parse_potcar_metadata_bytes(block)
        valence = re.findall(rb"\bZVAL\s*=\s*([^\s;]+)", block)
        if len(metadata["symbols"]) != 1 or len(valence) != 1 or not metadata["potential_family"]:
            raise ValueError("missing_or_ambiguous_potcar_dataset_identity")
        zval = float(valence[0].upper().replace(b"D", b"E"))
        if not math.isfinite(zval) or zval <= 0:
            raise ValueError("invalid_potcar_valence")
        datasets.append({"symbol": metadata["symbols"][0], "potential_family": metadata["potential_family"],
                         "sha256": hashlib.sha256(block).hexdigest(), "zval": zval})
    if not datasets or raw[start:].strip():
        raise ValueError("incomplete_potcar_dataset")
    return datasets


def vasp_submit_resource_policy(family: str) -> JsonDict:
    policies: dict[str, JsonDict] = {
        "static": {
            "priority_class": "standard",
            "default_walltime": "08:00:00",
            "default_nodes": 1,
            "min_cpus": 32,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores", "compute"],
        },
        "relax": {
            "priority_class": "expensive",
            "default_walltime": "24:00:00",
            "default_nodes": 1,
            "min_cpus": 52,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores", "compute"],
        },
        "neb": {
            "priority_class": "very_expensive",
            "default_walltime": "48:00:00",
            "default_nodes": 1,
            "min_cpus": 64,
            "prefer_high_cpu": True,
            "partition_preferences": ["64cores", "52cores"],
        },
        "dos_band": {
            "priority_class": "standard",
            "default_walltime": "12:00:00",
            "default_nodes": 1,
            "min_cpus": 32,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores", "compute"],
        },
        "phonon": {
            "priority_class": "expensive",
            "default_walltime": "48:00:00",
            "default_nodes": 1,
            "min_cpus": 64,
            "prefer_high_cpu": True,
            "partition_preferences": ["64cores", "52cores"],
        },
        "aimd": {
            "priority_class": "very_expensive",
            "default_walltime": "72:00:00",
            "default_nodes": 1,
            "min_cpus": 64,
            "prefer_high_cpu": True,
            "partition_preferences": ["64cores", "52cores"],
        },
        "soc_magnetism": {
            "priority_class": "expensive",
            "default_walltime": "24:00:00",
            "default_nodes": 1,
            "min_cpus": 64,
            "prefer_high_cpu": True,
            "partition_preferences": ["64cores", "52cores"],
        },
        "charge_post": {
            "priority_class": "standard",
            "default_walltime": "04:00:00",
            "default_nodes": 1,
            "min_cpus": 32,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores", "compute"],
        },
        "defect": {
            "priority_class": "expensive",
            "default_walltime": "36:00:00",
            "default_nodes": 1,
            "min_cpus": 52,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores"],
        },
        "hybrid": {
            "priority_class": "very_expensive",
            "default_walltime": "72:00:00",
            "default_nodes": 1,
            "min_cpus": 64,
            "prefer_high_cpu": True,
            "partition_preferences": ["64cores", "52cores"],
        },
        "elastic_eos": {
            "priority_class": "expensive",
            "default_walltime": "48:00:00",
            "default_nodes": 1,
            "min_cpus": 52,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores"],
        },
        "restart": {
            "priority_class": "standard",
            "default_walltime": "24:00:00",
            "default_nodes": 1,
            "min_cpus": 52,
            "prefer_high_cpu": False,
            "partition_preferences": ["52cores", "64cores", "compute"],
        },
    }
    normalized = normalize_task_family(family)
    policy = dict(policies.get(normalized, policies["relax"]))
    policy["family"] = normalized
    return policy

def positive_int(value: object, *, default: int) -> int:
    try:
        parsed = int(str(value))
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def infer_ionic_family(incar: Mapping[str, object], *, include_aimd: bool = False) -> str | None:
    """Infer ordinary static or optimization runs. Campaigns also recognize explicit MD."""
    def integer(key: str, default: int) -> int | None:
        value = incar.get(key, default)
        if type(value) is int:
            return value
        if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]{1,10}", value.strip()):
            return int(value)
        return None

    if integer("IMAGES", 0) != 0 or "ICHAIN" in incar:
        return None
    nsw = integer("NSW", 0)
    if nsw == 0:
        return "static"
    if include_aimd and nsw is not None and nsw > 0 and integer("IBRION", -1) == 0:
        return "aimd"
    if nsw is None or nsw < 0 or integer("IBRION", 0) not in (1, 2, 3):
        return None
    isif = integer("ISIF", 2)
    if isif is None or not 0 <= isif <= 8:
        return None
    return "cell_relax" if isif >= 3 else "relax"


def normalize_task_family(family: str) -> str:
    aliases = {
        "band": "dos_band",
        "dos": "dos_band",
        "dosband": "dos_band",
        "continuation": "restart",
        "continue": "restart",
        "cont": "restart",
        "recover": "restart",
        "recovery": "restart",
        "ci_neb": "neb",
        "cineb": "neb",
        "md": "aimd",
        "molecular_dynamics": "aimd",
        "soc": "soc_magnetism",
        "magnetism": "soc_magnetism",
        "charge": "charge_post",
        "bader": "charge_post",
        "elf": "charge_post",
        "locpot": "charge_post",
        "eos": "elastic_eos",
        "elastic": "elastic_eos",
        "hse": "hybrid",
        "gw": "hybrid",
        "rpa": "hybrid",
        "adsorption_relax": "adsorption",
        "adsorbate_relax": "adsorption",
        "surface_adsorption_relax": "adsorption",
    }
    return aliases.get(family, family)


def summarize_outcar_tail(text: str) -> JsonDict:
    lower = text.lower()
    return {
        "completed": "general timing and accounting informations" in lower
        or "voluntary context switches" in lower,
        "reached_required_accuracy": "reached required accuracy" in lower,
        "nelm_reached": detect_nelm_reached(text),
        "error_markers": collect_outcar_error_markers(text),
    }

def parse_toten_energy(text: str) -> float | None:
    return last_finite_record_float(text, r"free[ \t]+energy[ \t]+TOTEN[ \t]*=")

def last_finite_record_float(text: str, marker_pattern: str) -> float | None:
    """Select the last record, then validate its whole numeric token on that line."""
    token = None
    for match in re.finditer(marker_pattern + r"[ \t]*(?P<record_value>\S*)", text, re.I):
        token = match.group("record_value")
    if token is None or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?", token):
        return None
    value = float(token)
    return value if math.isfinite(value) else None

def check_static(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    if "NSW" in incar and int_or_none(incar["NSW"]) != 0:
        blockers.append("static_requires_nsw_zero")
    if mode != "preflight" and "OSZICAR" not in files:
        blockers.append("missing_oszicar")
    if mode != "preflight" and "OUTCAR" not in files and "vasprun.xml" not in files:
        blockers.append("missing_static_output")
    # Consume the same full-file observation as the SCF diagnosis. Rereading a
    # growing OUTCAR here could pair one run's stopping test with another energy.
    outcar_summary = diagnosis.get("outcar_summary") or {}
    energy = outcar_summary.get("total_energy_ev")
    if mode != "preflight" and "OUTCAR" in files and not outcar_summary.get("completed"):
        blockers.append("static_outcar_not_normally_terminated")
    if mode != "preflight" and "OUTCAR" in files and energy is None:
        blockers.append("static_energy_unparseable")
    if mode == "acceptance":
        convergence = diagnosis.get("convergence") or {}
        if convergence.get("status") != "converged" or convergence.get("mode") != "electronic_only":
            blockers.append("static_electronic_convergence_unverified")
        if outcar_summary.get("error_markers") or outcar_summary.get("source_unchanged") is False:
            blockers.append("static_outcar_failed_or_changed")
    failure = diagnosis.get("failure_class")
    if failure not in {
        "converged",
        "not_enough_output",
        "converged_missing_contcar",
        "completed_without_required_accuracy",
    } and not (mode == "preflight" and failure == "missing_outputs"):
        warnings.append("static_diagnosis_not_clean")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "outputs": existing_names(
                files, ["OUTCAR", "OSZICAR", "vasprun.xml", "CHGCAR", "WAVECAR"]
            ),
            "normal_termination": bool(outcar_summary.get("completed")),
            "energy_ev": energy,
        },
    }

def check_relax(
    _workdir: Path, incar: dict[str, str], files: dict[str, Path], diagnosis: JsonDict, mode: str
) -> JsonDict:
    blockers = []
    warnings = []
    if (int_or_none(incar.get("NSW")) or 0) <= 0:
        blockers.append("relax_requires_ionic_steps")
    if mode != "preflight" and "CONTCAR" not in files:
        blockers.append("missing_contcar")
    if mode != "preflight" and "OSZICAR" not in files:
        blockers.append("missing_oszicar")
    failure = diagnosis.get("failure_class")
    if failure not in {"converged", "not_enough_output"} and not (
        mode == "preflight" and failure == "missing_outputs"
    ):
        warnings.append("relax_diagnosis_not_clean")
    return {
        "blockers": blockers,
        "warnings": warnings,
        "details": {
            "outputs": existing_names(files, ["CONTCAR", "OUTCAR", "OSZICAR", "vasprun.xml"])
        },
    }

def existing_names(files: dict[str, Path], names: list[str]) -> list[str]:
    return [name for name in names if name in files]

def int_or_none(value: str | None) -> int | None:
    """Accept exact integer settings, never truncate a step count or switch."""
    if value is None or isinstance(value, bool):
        return None
    token = str(value).strip()
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eEdD][+-]?[0-9]+)?", token):
        return None
    try:
        number = Decimal(token.upper().replace("D", "E"))
    except InvalidOperation:
        return None
    if number.adjusted() > 9 or number != number.to_integral_value():
        return None
    return int(number)
