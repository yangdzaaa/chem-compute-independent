"""Raw POSCAR checks shared by the independent render workers and ASE conversion."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from itertools import islice
from pathlib import Path


class SemanticComparisonError(ValueError):
    """Raised when independent VASP parser semantics disagree."""


def require_sha256(value: str, field: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise SemanticComparisonError(f"{field}_must_be_sha256")


def validated_raw_vasp(
    raw_path: Path, expected_sha256: str
) -> tuple[bytes, list[list[bytes]] | None]:
    require_sha256(expected_sha256, "raw_input_sha256")
    raw_bytes = raw_path.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() != expected_sha256:
        raise SemanticComparisonError("raw_input_sha256_mismatch")
    return raw_bytes, validate_vasp_selective_flags(raw_bytes.splitlines(), require_species=True)


def validate_vasp_selective_flags(
    lines: Iterable[bytes], *, require_species: bool = False
) -> list[list[bytes]] | None:
    """Validate Direct flags before ASE can interpret unknown tokens as mobile.

    VASP 4 lists counts one line earlier. Only the ASE conversion path accepts
    that header. Independent review requires the explicit species evidence.
    """
    stream = iter(lines)
    header = list(islice(stream, 8))
    if len(header) < 8:
        raise SemanticComparisonError("raw_vasp_too_short")
    symbols = header[5].split()
    if not symbols:
        raise SemanticComparisonError("vasp4_species_evidence_required")
    try:
        int(symbols[0])
    except ValueError:
        counts = header[6]
        if not header[7].strip().lower().startswith(b"s"):
            return None
        next(stream, None)  # coordinate mode
    else:
        if require_species:
            raise SemanticComparisonError("vasp4_species_evidence_required")
        counts = header[5]
        if not header[6].strip().lower().startswith(b"s"):
            return None

    # ASE checks for 'F' whereas pymatgen checks for 'T'. Both silently
    # accept unexpected text, but infer opposite constraints.
    try:
        atom_counts = [int(token) for token in counts.split(b"!")[0].split()]
        count = sum(atom_counts)
        if count < 1 or min(atom_counts) < 0:
            raise ValueError("invalid VASP atom count")
        rows = [line.split()[3:6] for line in islice(stream, count)]
    except ValueError as exc:
        raise SemanticComparisonError("invalid_atom_counts") from exc
    if len(rows) != count or any(
        len(row) != 3 or any(flag not in (b"F", b"T") for flag in row) for row in rows
    ):
        raise SemanticComparisonError("invalid_selective_dynamics_flags")
    return rows
