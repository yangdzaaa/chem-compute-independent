"""Data-only exchange with a separately run CatMAP model."""

import json
import math
from hashlib import sha256

from pydantic import Field, model_validator

from .kinetic_handoff import Input, Name
from .open_kinetics import Amount, Count, Positive

_FORMAT = "chem.compute.catmap-data.v1"


def _payload_digest(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(encoded).hexdigest()


class CatMapStep(Input):
    id: Name
    reactants: dict[Name, Count] = Field(min_length=1)
    products: dict[Name, Count] = Field(min_length=1)
    forward_barrier_ev: float = Field(ge=0)
    reverse_barrier_ev: float = Field(ge=0)
    evidence: Name


class CatMapExportInput(Input):
    model_profile: Name
    temperature_k: Positive
    pressure_bar: Positive
    gas_partial_pressures_bar: dict[Name, Amount] = Field(default_factory=dict, max_length=128)
    site_density_mol_cm2: Positive
    descriptor_names: list[Name] = Field(min_length=1, max_length=32)
    descriptor_values: list[list[float]] = Field(min_length=1, max_length=4096)
    barrier_reference_descriptor: list[float] = Field(min_length=1, max_length=32)
    species_names: list[Name] = Field(min_length=1, max_length=128)
    coverage_species: list[Name] = Field(min_length=1, max_length=128)
    steps: list[CatMapStep] = Field(min_length=1, max_length=256)
    source: Name

    @model_validator(mode="after")
    def validate_grid(self):
        if len(set(self.descriptor_names)) != len(self.descriptor_names):
            raise ValueError("catmap_descriptor_names_must_be_distinct")
        if any(
            len(row) != len(self.descriptor_names) or any(not math.isfinite(value) for value in row)
            for row in self.descriptor_values
        ):
            raise ValueError("catmap_descriptor_grid_must_be_finite_and_rectangular")
        if len({tuple(row) for row in self.descriptor_values}) != len(self.descriptor_values):
            raise ValueError("catmap_descriptor_points_must_be_distinct")
        if self.barrier_reference_descriptor not in self.descriptor_values:
            raise ValueError("catmap_barrier_reference_requires_exported_descriptor_point")
        if len({step.id for step in self.steps}) != len(self.steps):
            raise ValueError("catmap_step_ids_must_be_distinct")
        declared = set(self.species_names)
        if len(declared) != len(self.species_names):
            raise ValueError("catmap_species_must_be_distinct")
        if len(set(self.coverage_species)) != len(self.coverage_species) or (
            set(self.coverage_species) - declared
        ):
            raise ValueError("catmap_coverage_species_must_be_distinct_and_declared")
        if self.gas_partial_pressures_bar and (
            self.gas_partial_pressures_bar.keys() - (declared - set(self.coverage_species))
            or not math.isclose(
                math.fsum(self.gas_partial_pressures_bar.values()), self.pressure_bar
            )
        ):
            raise ValueError("catmap_partial_pressures_require_declared_gas_and_matching_total")
        if any((set(step.reactants) | set(step.products)) - declared for step in self.steps):
            raise ValueError("catmap_step_species_must_be_declared")
        return self


def catmap_export(data):
    config = CatMapExportInput.model_validate(data)
    payload = {
        "format": _FORMAT,
        "model_profile": config.model_profile,
        "conditions": {
            "temperature_k": config.temperature_k,
            "pressure_bar": config.pressure_bar,
            "gas_partial_pressures_bar": config.gas_partial_pressures_bar,
            "site_density_mol_cm2": config.site_density_mol_cm2,
        },
        "descriptors": {
            "names": config.descriptor_names,
            "values": config.descriptor_values,
            "barrier_reference": config.barrier_reference_descriptor,
        },
        "species_names": config.species_names,
        "coverage_species": config.coverage_species,
        "steps": [step.model_dump(mode="json") for step in config.steps],
        "source": config.source,
        "execution_policy": "data_only_no_python_or_input_execution",
    }
    return {
        "type": "catmap_data_export",
        "format": payload["format"],
        "payload": payload,
        "payload_sha256": _payload_digest(payload),
        "readback": {
            "status": "validated_data_only",
            "coverage_source": "external_catmap_replay_required",
            "scientific_qualification": "not_assessed",
        },
    }


class CatMapCoveragePoint(Input):
    descriptor: list[float] = Field(min_length=1, max_length=32)
    coverage: dict[Name, float] = Field(min_length=1, max_length=128)


class CatMapCoverageResult(Input):
    source_version: Name
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    points: list[CatMapCoveragePoint] = Field(min_length=1, max_length=4096)


class CatMapReadbackInput(Input):
    payload: dict
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    result: CatMapCoverageResult | None = None


def catmap_schema(mode):
    if mode == "export":
        return CatMapExportInput.model_json_schema()
    if mode == "readback":
        return CatMapReadbackInput.model_json_schema()
    raise ValueError("catmap_schema_requires_export_or_readback")


def catmap_readback(data):
    receipt = CatMapReadbackInput.model_validate(data)
    root = receipt.payload
    if root.get("format") != _FORMAT:
        raise ValueError("catmap_readback_requires_canonical_export")
    if _payload_digest(root) != receipt.payload_sha256:
        raise ValueError("catmap_readback_payload_digest_mismatch")
    conditions = root.get("conditions") or {}
    descriptors = root.get("descriptors") or {}
    checked = CatMapExportInput.model_validate(
        {
            "model_profile": root.get("model_profile"),
            "temperature_k": conditions.get("temperature_k"),
            "pressure_bar": conditions.get("pressure_bar"),
            "gas_partial_pressures_bar": conditions.get("gas_partial_pressures_bar"),
            "site_density_mol_cm2": conditions.get("site_density_mol_cm2"),
            "descriptor_names": descriptors.get("names"),
            "descriptor_values": descriptors.get("values"),
            "barrier_reference_descriptor": descriptors.get("barrier_reference"),
            "species_names": root.get("species_names"),
            "coverage_species": root.get("coverage_species"),
            "steps": root.get("steps"),
            "source": root.get("source"),
        }
    )
    canonical = catmap_export(checked.model_dump(mode="json"))
    if canonical["payload"] != root or canonical["payload_sha256"] != receipt.payload_sha256:
        raise ValueError("catmap_readback_payload_digest_mismatch")
    if receipt.result is not None:
        expected = {tuple(row) for row in checked.descriptor_values}
        seen = set()
        for row in receipt.result.points:
            descriptor = tuple(row.descriptor)
            if descriptor not in expected or descriptor in seen:
                raise ValueError("catmap_result_requires_distinct_exported_descriptor_points")
            seen.add(descriptor)
            if row.coverage.keys() != set(checked.coverage_species) or any(
                value < 0 or value > 1 for value in row.coverage.values()
            ):
                raise ValueError("catmap_result_requires_declared_coverage_fractions")
        canonical["result"] = receipt.result.model_dump(mode="json")
        canonical["readback"].update(
            status="external_coverage_replayed",
            coverage_source="caller_supplied_catmap_result",
            evidence_kind="caller_supplied_replay",
            evaluated_points=len(seen),
            missing_points=len(expected - seen),
        )
    return dict(
        canonical,
        type="catmap_data_readback",
    )
