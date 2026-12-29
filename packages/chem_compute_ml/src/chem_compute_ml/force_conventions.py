"""Check Cartesian eV/Å receipts before coercing JSON components to floats."""

from collections.abc import Mapping

from chem_compute_ml.local_worker import compatible_force_units as compatible_force_units
from chem_compute_ml.local_worker import finite_json_number


def valid_force_vectors(values: object, count: int | None = None) -> bool:
    return (
        isinstance(values, (list, tuple))
        and bool(values)
        and (count is None or len(values) == count)
        and all(
            isinstance(v, (list, tuple)) and len(v) == 3 and all(map(finite_json_number, v))
            for v in values
        )
    )


def raw_prediction(record: Mapping[str, object], count: int | None = None) -> bool:
    # MLP score v1 and the original disagreement cache stored raw vectors
    # without a basis field. An explicit contradictory declaration wins.
    return (
        record.get("force_basis", "raw") == "raw"
        and compatible_force_units(record)
        and valid_force_vectors(record.get("forces_ev_per_angstrom"), count)
    )
