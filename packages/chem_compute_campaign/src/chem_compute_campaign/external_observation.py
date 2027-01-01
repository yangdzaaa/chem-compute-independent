"""Read hash-bound, local text results. No backend execution or qualification."""

import hashlib
import json
import math
import re
from itertools import pairwise
from pathlib import Path

from ase.units import Hartree, Rydberg

from .kinetic_handoff import Input, Name


class OutputFile(Input):
    path: Name
    sha256: Name
    fragment_sha256: Name
    exit_code: int

    def load(self, digest):
        if self.exit_code != 0 or self.fragment_sha256 != digest:
            raise ValueError("failed_run_or_fragment_mismatch")
        path = Path(self.path)
        try:
            if not path.is_absolute() or path.is_symlink() or not path.is_file():
                raise ValueError("local_regular_output_required")
            with path.open("rb") as stream:
                content = stream.read(16 * 1024 * 1024 + 1)
        except OSError as exc:
            raise ValueError("output_unreadable") from exc
        if len(content) > 16 * 1024 * 1024 or hashlib.sha256(content).hexdigest() != self.sha256:
            raise ValueError("output_too_large_or_changed")
        return content.decode()


def fragment_hash(value):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _pyscf_input(text, fragment):
    """Cross-check PySCF Mole.dump_input (verbosity 4), not just two caller-supplied hashes."""
    before, _, after = text.partition("converged SCF energy")
    if "[INPUT]" in after:
        raise ValueError("pyscf_input_after_result")
    if "[INPUT]" not in before:
        # A terse SCF line remains an observation, not proof of which molecule ran.
        return {"printed_input_check": "unavailable"}
    if fragment is None:
        raise ValueError("pyscf_input_fragment_required")
    atoms = fragment["atom"]
    expected = {
        "num. atoms": len(atoms), "charge": fragment["charge"],
        "spin (= nelec alpha-beta = 2S)": fragment["spin"],
    }
    for label, value in expected.items():
        fields = re.findall(r"^\[INPUT\] " + re.escape(label) + r" = ([^\n]*)$", before, re.M)
        if fields != [str(value)]:
            raise ValueError("pyscf_input_state_mismatch")
    rows = re.findall(r"^\[INPUT\][ \t]*([0-9]+[ \t]+[^\n]*)$", before, re.M)
    if len(rows) != len(atoms):
        raise ValueError("pyscf_input_geometry_incomplete")
    for index, (line, (symbol, coords)) in enumerate(zip(rows, atoms, strict=True), 1):
        fields = line.split()
        if (len(fields) < 6 or fields[:2] != [str(index), symbol] or fields[5] != "AA"
                or not all(math.isclose(float(x), y, rel_tol=0, abs_tol=1e-10)
                           for x, y in zip(fields[2:5], coords, strict=True))):
            raise ValueError("pyscf_input_geometry_mismatch")
    # Report printed model labels only. Neither these nor the geometry check
    # establish the adequacy of the model for a particular question.
    model = {}
    for label, key in (("method", "method"), ("basis", "basis"), ("XC functionals", "xc")):
        values = re.findall(r"^" + label + r" = ([A-Za-z0-9_+*(),./-]{1,100})$", before, re.M)
        if len(values) == 1:
            model[key] = values[0]
    return {"printed_input_check": "matched", "printed_model": model}


def _parse(engine, text, count, *, pyscf_fragment=None):
    if re.search(
        r"SCF run NOT converged|convergence NOT achieved|SCF not converged|^ERROR:",
        text,
        re.M | re.I,
    ):
        raise ValueError("backend_failure")
    if engine == "plumed":
        fields = ["#! FIELDS time " + " ".join(f"d{i + 1}" for i in range(count))]
        if [s.strip() for s in text.splitlines() if s.startswith("#! FIELDS")] != fields:
            raise ValueError("colvar_fields_mismatch")
        rows = [
            [float(x) for x in line.split()]
            for line in text.splitlines()
            if line.strip() and not line.startswith("#")
        ]
        if (
            not rows
            or any(
                len(r) != count + 1 or not all(map(math.isfinite, r)) or min(r[1:]) < 0
                for r in rows
            )
            or any(a[0] >= b[0] for a, b in pairwise(rows))
        ):
            raise ValueError("invalid_distance_series")
        return dict(samples=len(rows), last_angstrom=rows[-1][1:])
    if engine == "lammps":
        if re.findall(r"^\s*units\s+(\w+)", text, re.M) != ["metal"]:
            raise ValueError("require_lammps_metal_units")
        sections = re.findall(
            r"^(Step[^\n]*\bTotEng\b[^\n]*)\n(.*?)^Loop time of ", text, re.M | re.S
        )
        if len(sections) != 1 or text.count("Loop time of ") != 1:
            raise ValueError("single_complete_thermo_section_required")
        header, body = sections[0]
        tokens = body.splitlines()
        if not tokens or len(tokens[-1].split()) != len(header.split()):
            raise ValueError("incomplete_thermo_row")
        values = [tokens[-1].split()[header.split().index("TotEng")]]
        factor, unit = 1.0, "eV"
    else:
        pattern, terminal, factor, unit = {
            "cp2k": (
                r"^\s*ENERGY\|\s+Total FORCE_EVAL .*energy \[a\.u\.\]:\s*(\S+)",
                "PROGRAM ENDED AT",
                Hartree,
                "Ha",
            ),
            "qe": (r"^\s*!\s+total energy\s*=\s*(\S+)\s+Ry\b", "JOB DONE.", Rydberg, "Ry"),
            "pyscf": (
                r"^\s*converged SCF energy\s*=\s*(\S+)",
                "converged SCF energy",
                Hartree,
                "Ha",
            ),
        }[engine]
        matches = list(re.finditer(pattern, text, re.M))
        if text.count(terminal) != 1:
            raise ValueError("missing_or_ambiguous_termination")
        if engine in {"qe", "cp2k"} and any(text.index(terminal) < row.end() for row in matches):
            raise ValueError("energy_after_backend_termination")
        values = [row[1] for row in matches]
    if len(values) != 1 or not math.isfinite(float(values[0]) * factor):
        raise ValueError("unique_finite_energy_required")
    return dict(
        energy_ev=float(values[0]) * factor, source_unit=unit, source_value=float(values[0]),
        **(_pyscf_input(text, pyscf_fragment) if engine == "pyscf" else {}),
    )


def observe(outputs, digests, count, *, pyscf_fragment=None):
    return {
        key: dict(
            **_parse(key, file.load(digests[key]), count, pyscf_fragment=pyscf_fragment),
            kind="observation",
            source=file.path,
            sha256=file.sha256,
            scientific_qualification=False,
        )
        for key, file in outputs.items()
    }
