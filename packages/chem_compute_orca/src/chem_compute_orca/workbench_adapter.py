"""Container-preserving ORCA Cartesian and parameter edits for shared projects."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Any

from chem_compute_core.project_scientific import (
    ScientificEditError,
    checked_geometry,
    require_fixed_sites,
    same_geometry,
    structure_capabilities,
    structure_dto,
)
from chem_compute_core.project_structure_io import read_xyz_structure, write_xyz_structure

from chem_compute_orca.inputs import (
    PAL_SHORTHAND,
    angstrom_per_unit,
    inspect_input,
    replace_positions,
    state_value,
)


class OrcaWorkbenchAdapter:
    engine = "orca"

    def supports_structure(self, path: str, content: bytes) -> bool:
        return PurePosixPath(path).suffix.lower() in {".inp", ".xyz", ".extxyz"}

    def read_structure(self, path: str, content: bytes) -> dict[str, Any]:
        if PurePosixPath(path).suffix.lower() in {".xyz", ".extxyz"}:
            return read_xyz_structure(self.engine, path, content)
        parsed = inspect_input(content.decode("utf-8"))
        factor = angstrom_per_unit(parsed["input_length_unit"])
        blockers = parsed["blockers"].copy()
        if not parsed["atoms"]:
            blockers.append("orca_inline_cartesian_geometry_required_for_edit")
        return structure_dto(
            engine=self.engine,
            path=path,
            content=content,
            format="orca-input",
            symbols=[atom[0] for atom in parsed["atoms"]],
            positions=[[value * factor for value in atom[1]] for atom in parsed["atoms"]],
            cell=[[0.0, 0.0, 0.0] for _ in range(3)],
            pbc=[False, False, False],
            blockers=blockers,
            capabilities=structure_capabilities(
                {
                    "coordinates": True,
                    "cell": "orca_molecular_input_has_no_periodic_cell",
                    "elements": "orca_requires_fixed_site_mapping",
                    "atom_count": "orca_requires_fixed_site_mapping",
                    "constraints": "orca_constraints_preserved_in_raw_input",
                },
                blockers=blockers,
                precision={"coordinates": 1e-10},
                requires_regeneration={"coordinates": ["input_bundle_check"]},
                save_formats=("xyz", "extxyz"),
            ),
            metadata={
                "adapter_version": "orca-workbench-v1",
                "length_unit": "angstrom",
                "input_length_unit": parsed["input_length_unit"],
                "charge": parsed["charge"],
                "multiplicity": parsed["multiplicity"],
                "site_mapping_policy": "fixed_order_and_elements",
            },
        )

    def write_structure(self, path: str, content: bytes, geometry: Mapping[str, Any]) -> bytes:
        if PurePosixPath(path).suffix.lower() in {".xyz", ".extxyz"}:
            return write_xyz_structure(self.engine, path, content, geometry)
        original = self.read_structure(path, content)
        if original["blockers"]:
            raise ScientificEditError("orca_geometry_edit_blocked", blockers=original["blockers"])
        proposed = checked_geometry(geometry)
        require_fixed_sites(original, proposed)
        if proposed.get("constraints"):
            raise ScientificEditError("orca_constraints_preserved_in_raw_input")
        if proposed["pbc"] != original["pbc"] or proposed["cell"] != original["cell"]:
            raise ScientificEditError("orca_molecular_input_has_no_periodic_cell")
        if same_geometry(original, proposed):
            return content
        text = content.decode("utf-8")
        parsed = inspect_input(text)
        output = replace_positions(parsed, proposed["positions"]).encode()
        if not same_geometry(self.read_structure(path, output), proposed, atol=1e-10):
            raise ScientificEditError("orca_geometry_round_trip_mismatch")
        return output

    def supports_parameters(self, path: str, content: bytes) -> bool:
        return PurePosixPath(path).suffix.lower() == ".inp"

    def read_parameters(self, path: str, content: bytes) -> dict[str, Any]:
        text = content.decode("utf-8")
        parsed = inspect_input(text)
        return {
            "engine": self.engine,
            "path": path,
            "source_sha256": sha256(content).hexdigest(),
            "raw_text": text,
            "fields": [
                {"key": key, "value": parsed[key], "editable": True}
                for key in ("keywords", "charge", "multiplicity", "nprocs", "maxcore_mb")
            ],
            "blockers": [],
            "metadata": {
                "adapter_version": "orca-workbench-v1",
                "defaults_applied": False,
                "input_check_blockers": parsed["blockers"],
            },
        }

    def write_parameters(self, path: str, content: bytes, request: Mapping[str, Any]) -> bytes:
        if "raw_text" in request:
            if "updates" in request or not isinstance(request["raw_text"], str):
                raise ScientificEditError("choose_raw_text_or_parameter_updates")
            inspect_input(request["raw_text"])
            return request["raw_text"].encode()
        updates = request.get("updates")
        if not isinstance(updates, Mapping):
            raise ScientificEditError("parameter_updates_required")
        if not updates:
            return content
        text = content.decode("utf-8")
        parsed = inspect_input(text)
        if parsed["blockers"]:
            raise ScientificEditError(
                "orca_ambiguous_input_requires_raw_edit", blockers=parsed["blockers"]
            )
        newline = "\r\n" if "\r\n" in text else "\n"
        edits = []
        for key, value in updates.items():
            if key == "keywords":
                if (
                    not isinstance(value, str)
                    or not value.strip()
                    or any(c in value for c in "\r\n\0!#")
                ):
                    raise ScientificEditError("orca_keywords_parameter_invalid")
                matches = parsed["keyword_matches"]
                # inspect_input masks comments with spaces to retain offsets.
                # Edit only the keyword spans, keeping annotations and CRLF.
                for index, match in enumerate(matches):
                    end = match.start(1) + len(match[1].rstrip())
                    start = match.start(1) if index == 0 else match.start(1) - 1
                    edits.append((start, end, " " + value.strip() if index == 0 else ""))
            elif key in {"charge", "multiplicity"}:
                continue
            elif key in {"nprocs", "maxcore_mb"}:
                if type(value) is not int or value < 1:
                    raise ScientificEditError("orca_resource_parameter_invalid")
                if key == "maxcore_mb":
                    matches = parsed["maxcore_matches"]
                    edits.append(
                        (matches[0].start(1), matches[0].end(1), str(value))
                        if matches
                        else (0, 0, f"%maxcore {value}{newline}")
                    )
                elif parsed["nprocs_matches"]:
                    match = parsed["nprocs_matches"][0]
                    offset = parsed["pal_matches"][0].start()
                    edits.append((offset + match.start(1), offset + match.end(1), str(value)))
                else:
                    if "keywords" in updates:
                        requested = str(updates["keywords"])
                        if PAL_SHORTHAND.search(requested):
                            if PAL_SHORTHAND.findall(requested) != [str(value)]:
                                raise ScientificEditError("orca_parallel_resource_conflict")
                            continue
                    elif PAL_SHORTHAND.search(parsed["keywords"]):
                        if value == parsed["nprocs"]:
                            continue
                        # ORCA only supports shorthand for selected counts.
                        # Use the general block syntax for arbitrary counts.
                        for match in parsed["keyword_matches"]:
                            if token := PAL_SHORTHAND.search(match[1]):
                                offset = match.start(1)
                                start = offset + token.start() if match[1].strip() != token[0] else offset - 1
                                edits.append((start, offset + token.end(), ""))
                    edits.append((0, 0, f"%pal nprocs {value} end{newline}"))
            else:
                raise ScientificEditError("orca_parameter_key_not_supported")
        if "charge" in updates or "multiplicity" in updates:
            charge, multiplicity = (
                updates.get("charge", parsed["charge"]),
                updates.get("multiplicity", parsed["multiplicity"]),
            )
            if (type(charge) is not int or type(multiplicity) is not int
                    or state_value(charge) is None or state_value(multiplicity, minimum=1) is None):
                raise ScientificEditError("orca_charge_multiplicity_invalid")
            match = parsed["geometry_match"]
            edits.append((match.start(2), match.end(3), f"{charge} {multiplicity}"))
        for start, end, value in sorted(edits, reverse=True):
            text = text[:start] + value + text[end:]
        if "keywords" in updates:
            changed = inspect_input(text)
            for blocker in ("orca_conflicting_coordinate_units", "orca_parallel_resource_conflict",
                            "orca_nprocs_invalid"):
                if blocker in changed["blockers"]:
                    raise ScientificEditError(blocker)
            if changed["input_length_unit"] != parsed["input_length_unit"]:
                if parsed["geometry_source"]:
                    raise ScientificEditError("orca_unit_change_requires_matching_xyzfile")
                geometry = self.read_structure(path, text.encode())
                geometry["positions"] = self.read_structure(path, content)["positions"]
                return self.write_structure(path, text.encode(), geometry)
        return text.encode()
