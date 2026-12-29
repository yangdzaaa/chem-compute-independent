"""Validate raw declarations before ASE and RDKit collapse duplicate keys."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from numbers import Integral
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol


MAX_STATE_INTEGER = 2**53 - 1


def state_integer(value: object, field: str) -> int:
    """Keep signed integer labels exact across Python, text and JSON readers."""
    if isinstance(value, str):
        token = value.strip()
        if re.fullmatch(r"[+-]?[0-9]{1,16}", token):
            value = int(token)
    if (type(value) is not int or abs(value) > MAX_STATE_INTEGER
            or (field == "multiplicity" and value < 1)
            or (field == "electron_count" and value < 0)):
        raise ValueError("invalid_" + field)
    return value


def check_molecular_state(nuclear_charge: int, charge: int, multiplicity: int | None) -> None:
    """Necessary electron counts only, as in molecular_irc.continuation_seed."""
    electrons = nuclear_charge - charge
    if electrons < 0 or (
        multiplicity is not None
        and (not 1 <= multiplicity <= electrons + 1 or (electrons + 1 - multiplicity) % 2)
    ):
        raise ValueError("invalid_electronic_state")


_STATE = {"charge": "charge", "multiplicity": "multiplicity", "spin_multiplicity": "multiplicity"}
_CHARGE_ALIASES = ("total_charge", "net_charge")
_XYZ_STATE = {**_STATE, **{name: name for name in _CHARGE_ALIASES}}
XYZ_STATE_FIELDS = frozenset(_XYZ_STATE)
XYZ_COORDINATE_KEYS = frozenset({
    "coordinates", "coords", "coordinate_mode", "coordinate_type", "coord_type", "coord_mode",
})
XYZ_CARTESIAN = frozenset({"cartesian", "cart"})
ANGSTROM_UNITS = frozenset({"a", "å", "angstrom", "angstroms", "ångström", "ångströms"})
XYZ_UNIT_KEYS = frozenset({
    "unit",
    "units",
    "length_unit",
    "length_units",
    "coordinate_unit",
    "coordinate_units",
    "position_unit",
    "position_units",
    "distance_unit",
    "distance_units",
})
SD_CHARGE_FIELDS = ("charge", "formal_charge", "total_charge", "net_charge")
SD_PARENT_FIELDS = (
    "output_to_source",
    "source_frame",
    "source_sha256",
    "source_component_index",
    "source_records",
)
_SD_FIELDS = {
    **_STATE,
    **{
        k: k
        for k in (
            *SD_CHARGE_FIELDS,
            "spin",
            "donor_idx0",
            *SD_PARENT_FIELDS,
        )
    },
}
_HEADER = {
    **_XYZ_STATE,
    "properties": "Properties",
    "lattice": "Lattice",
    "pbc": "pbc",
    "periodic": "pbc",
    **dict.fromkeys(XYZ_COORDINATE_KEYS, "coordinates"),
    **{
        k: k
        for k in (
            "cc_sd_record",
            "cc_sd_source",
            "cc_sd_digest",
            "cc_sd_frame",
            "cc_sd_count",
            "cc_sd_binding",
            "native_ensemble_sha256",
            "native_frame_index",
            "spin",
        )
    },
}
_CLOSING = {'"': '"', "'": "'", "[": "]", "{": "}"}


def _check_units(key: str, value: object) -> None:
    if key.casefold() in XYZ_UNIT_KEYS and str(value).strip().casefold() not in ANGSTROM_UNITS:
        raise ValueError("unsupported_coordinate_unit")


def check_sd_fields(block: bytes, mol: Mol) -> None:
    """RDKit keeps only the last tag value. Check real data headers after the CTAB."""
    seen: set[str] = set()
    end = re.search(rb"(?m)^M  END[ \t]*\r?$", block)
    if end is None:
        return
    in_data = False
    for line in block[end.end() :].splitlines():
        if not line.strip():
            in_data = False
            continue
        if in_data:
            continue
        tag = re.match(rb"^>\s*[^<]*<([^<>]+)>", line)
        if not tag:
            continue
        in_data = True
        name = tag[1].decode("utf-8", errors="replace")
        lower = name.strip().casefold()
        key = _SD_FIELDS.get(lower, lower)
        if lower not in _SD_FIELDS and lower not in XYZ_UNIT_KEYS:
            continue
        if key in seen:
            raise ValueError(f"duplicate_sd_field:{key}")
        seen.add(key)
        if not mol.HasProp(name):
            raise ValueError(f"invalid_sd_field:{key}")
        value = mol.GetProp(name)
        _check_units(key, value)
        if key != name:
            mol.SetProp(key, value)
            # The original bytes remain in the bound SD record. Keep only one
            # spelling on the working graph so exporters that copy *_idx0 tags
            # cannot emit the same atom list twice.
            mol.ClearProp(name)


def _field_end(line: str, start: int, *, key: bool) -> int:
    """Use ASE's four delimiters and escapes, including whitespace around '='."""
    i = start
    closing = ""
    while i < len(line):
        char = line[i]
        if char == "\\":
            i += 2
            continue
        if closing:
            if char == closing:
                closing = ""
        elif i == start and char in _CLOSING:
            closing = _CLOSING[char]
        elif char.isspace() or (key and char == "="):
            break
        i += 1
    if closing and not key:
        raise ValueError("invalid_extxyz_header")
    return min(i, len(line))


def _fields(line: str) -> Iterator[tuple[str, str | None]]:
    i = 0
    while i < len(line):
        end = _field_end(line, i, key=True)
        key = line[i:end]
        i = end
        while i < len(line) and line[i].isspace():
            i += 1
        if i == len(line) or line[i] != "=":
            yield key, None
            continue
        i += 1
        while i < len(line) and line[i].isspace():
            i += 1
        end = _field_end(line, i, key=False)
        yield key, line[i:end]
        i = end
        while i < len(line) and line[i].isspace():
            i += 1


def _unquote(s: str) -> str:
    if len(s) > 1 and s[0] in _CLOSING and s[-1] == _CLOSING[s[0]]:
        return s[1:-1]
    return s


def xyz_boolean(token: str, *, field: str) -> bool:
    """ASE maps unrecognized logical columns to False, which changes frozen axes."""
    value = token.casefold()
    if value in {"true", "t", "1"}:
        return True
    if value in {"false", "f", "0"}:
        return False
    raise ValueError(f"invalid_extxyz_{field}")


def _integer_state(name: str, token: str) -> int:
    """Reject fractional declarations before float rounding or underflow."""
    from decimal import Decimal, InvalidOperation

    value = _unquote(token.removesuffix(","))
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"invalid_declared_{name}") from exc
    if (
        "_" in value
        or not number.is_finite()
        or number != number.to_integral_value()
        or number.copy_abs() > 2**53
    ):
        raise ValueError(f"invalid_declared_{name}")
    return int(number)


def xyz_header(line: str) -> dict[str, Any]:
    """Keep ASE type inference. Split before it can overwrite a previous declaration."""
    from ase.io.extxyz import key_val_str_to_dict

    parse: Callable[[str], dict[str, Any]] = key_val_str_to_dict
    if "=" not in line:
        return {"comment": line} if line else {}
    header: dict[str, Any] = {}
    sd_annotations: dict[str, str] = {}
    declared: set[str] = set()
    duplicate: str | None = None
    for raw, value in _fields(line.strip()):
        key = re.sub(r"\\(.)", r"\1", _unquote(raw))
        lower = key.casefold()
        canonical = _HEADER.get(lower, lower if lower in XYZ_UNIT_KEYS else key)
        if value is None:
            if lower not in _HEADER and lower not in XYZ_UNIT_KEYS:
                header.setdefault(key, True)
            continue
        if canonical in declared:
            if lower in _HEADER or lower in XYZ_UNIT_KEYS:
                raise ValueError(f"duplicate_extxyz_key:{canonical}")
            duplicate = canonical
        declared.add(canonical)
        if not key:
            continue
        if canonical in _XYZ_STATE:
            header[canonical] = _integer_state(
                "multiplicity" if canonical == "multiplicity" else "charge", value
            )
            continue
        if canonical == "native_ensemble_sha256":
            # A digit-only digest must not go through ASE numeric inference.
            header[canonical] = _unquote(value)
            continue
        if canonical == "native_frame_index":
            token = _unquote(value)
            if not re.fullmatch(r"[0-9]+", token):
                raise ValueError("invalid_native_frame_identity")
            header[canonical] = int(token)
            continue
        if lower in SD_CHARGE_FIELDS or lower == "spin":
            sd_annotations[canonical] = value
        if canonical == "pbc":
            flags = [
                xyz_boolean(flag, field="pbc") for flag in _unquote(value).replace(",", " ").split()
            ]
            if len(flags) not in (1, 3):
                raise ValueError("invalid_extxyz_pbc")
            header[canonical] = flags[0] if len(flags) == 1 else flags
            continue
        if lower in _HEADER or lower in XYZ_UNIT_KEYS:
            raw = canonical
        entry = parse(f"{raw}={value}")
        if canonical not in entry or len(entry) != 1:
            raise ValueError("invalid_extxyz_header")
        header[canonical] = entry[canonical]
    if duplicate and "Properties" in header:
        raise ValueError(f"duplicate_extxyz_key:{duplicate}")
    if "cc_sd_record" in header:
        # Only a bound SD carrier assigns graph semantics to these extra fields.
        for name, token in sd_annotations.items():
            header[name] = (
                _unquote(token.removesuffix(","))
                if name == "spin"
                else _integer_state("charge", token)
            )
    if "coordinates" in header and str(header["coordinates"]).strip().casefold() not in XYZ_CARTESIAN:
        raise ValueError("cartesian_xyz_required")
    for name in XYZ_UNIT_KEYS.intersection(header):
        _check_units(name, header[name])
    if "native_ensemble_sha256" in header and "spin" in sd_annotations:
        header["spin"] = _integer_state("multiplicity", sd_annotations["spin"])
    _resolve_state(header)
    return header


def normalize_trajectory_info(info: dict[str, Any]) -> None:
    """Validate typed ASE trajectory fields without stringifying native metadata."""
    seen: set[str] = set()
    for name in list(info):
        lower = name.casefold()
        if lower.startswith("cc_sd_"):
            # ASE traj does not retain the required cc_source_index array.
            raise ValueError("sd_graph_requires_extxyz_or_sdf")
        if (
            lower not in _XYZ_STATE
            and lower not in XYZ_UNIT_KEYS
            and lower not in {"spin", "native_ensemble_sha256", "native_frame_index"}
        ):
            continue
        key = _XYZ_STATE.get(lower, lower)
        if key in seen or (name != key and key in info):
            raise ValueError(f"duplicate_trajectory_key:{key}")
        seen.add(key)
        _check_units(key, info[name])
        if key != name:
            info[key] = info.pop(name)
    _resolve_state(info)


def _typed_integer(name: str, value: object) -> int:
    import numpy as np

    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(value, bool):
        raise ValueError(f"invalid_declared_{name}")
    try:
        number = int(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid_declared_{name}") from exc
    if value != number or abs(number) > 2**53 or (name == "multiplicity" and number < 1):
        raise ValueError(f"invalid_declared_{name}")
    return number


def ase_state_info(info: dict[str, Any]) -> dict[str, int]:
    """Validate raw typed ASE metadata too, without mutating the caller's frame."""
    if not info:
        return {}
    if not info.keys() <= {"charge", "multiplicity"}:
        # Pass only state fields. A graph carrier has its own separate checks.
        info = {
            k: v
            for k, v in info.items()
            if k.casefold() in _XYZ_STATE
            or k.casefold() in {"native_ensemble_sha256", "native_frame_index", "spin"}
        }
        normalize_trajectory_info(info)
    return {
        name: _typed_integer(name, info[name])
        for name in ("charge", "multiplicity")
        if name in info
    }


def _resolve_state(header: dict[str, Any]) -> None:
    """Coalesce independent *frame* declarations only after checking agreement."""
    for alias in _CHARGE_ALIASES:
        if alias not in header:
            continue
        value = _typed_integer("charge", header.pop(alias))
        charge = _typed_integer("charge", header.setdefault("charge", value))
        if charge != value:
            raise ValueError("conflicting_declared_charge")
    if "native_ensemble_sha256" not in header and "native_frame_index" not in header:
        return
    # The native conformer writer uses spin as a multiplicity. Generic XYZ
    # spin has no such universal convention.
    if "spin" in header:
        spin = _typed_integer("multiplicity", header["spin"])
        if _typed_integer("multiplicity", header.setdefault("multiplicity", spin)) != spin:
            raise ValueError("conflicting_native_multiplicity")
    digest = header.get("native_ensemble_sha256")
    frame = header.get("native_frame_index")
    if (
        not isinstance(digest, str)
        or not re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", digest)
        or isinstance(frame, bool)
        or not isinstance(frame, Integral)
        or frame < 0
    ):
        raise ValueError("invalid_native_frame_identity")
    header["native_ensemble_sha256"] = "sha256:" + digest.removeprefix("sha256:").lower()
