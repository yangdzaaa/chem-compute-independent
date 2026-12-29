"""A passing gate from an earlier parse cannot override contradictory source fields."""

import pytest
from chem_compute_gaussian.product_evidence import (
    GaussianDurableArtifactEvidence,
    assemble_gaussian_product_evidence,
)
from chem_compute_gaussian.toolkit import gate_gaussian_result
from packages.chem_compute_gaussian.tests.test_product_evidence import _context
from pydantic import ValidationError

CONDITIONS = {"temperature_kelvin": 298.15, "pressure_atm": 1.0}
TOTALS = {
    "sum_electronic_thermal_enthalpy_hartree": -74.937747,
    "sum_electronic_thermal_gibbs_hartree": -74.959907,
}


@pytest.fixture
def product(tmp_path):
    request = _context(tmp_path).request
    checksum = next(a.write_receipt.artifact_receipt.sha256 for a in request.artifact_evidence
                    if a.kind.value == "log_file")
    parsed = request.parsed_result
    data = dict(parsed.data, optimization_completed=True, stationary_point_found=True,
                conditions=CONDITIONS, thermochemistry=TOTALS, source_sha256=checksum)
    return request.model_copy(update={"parsed_result": parsed.model_copy(update={"data": data})})


def test_log_source_and_totals_match(product):
    result = assemble_gaussian_product_evidence(product)
    assert not result.blockers and result.provenance_graph is not None


def test_wrong_reference_cannot_enter_product_evidence(product):
    product.parsed_result.data.update(
        last_scf_energy_hartree=-74.965901,
        thermochemistry=dict(TOTALS, thermal_correction_gibbs_hartree=0.055994),
    )
    result = assemble_gaussian_product_evidence(product)
    assert "gaussian_thermal_electronic_reference_mismatch" in result.blockers
    assert result.provenance_graph is None


@pytest.mark.parametrize(("changes", "reason"), [
    ({"integrity_verified": "false"}, "artifact_readback_not_verified_log_file"),
    ({"content": b"other"}, "artifact_content_hash_mismatch:log_file"),
    ({"manifest_sha256": "0"*64}, "artifact_manifest_sha256_mismatch:log_file"),
    ({"content_sha256": "0"*64}, "artifact_content_sha256_mismatch:log_file"),
    ({"producing_run_id": "stale"}, "artifact_read_producing_run_mismatch:log_file"),
    ({"media_type": "application/octet-stream"}, "artifact_media_type_mismatch:log_file"),
])
def test_readback_drift_blocks_log_reuse(product, changes, reason):
    artifacts = [
        item.model_copy(update={"read_receipt": item.read_receipt.model_copy(update=changes)})
        if item.kind.value == "log_file" else item for item in product.artifact_evidence
    ]
    result = assemble_gaussian_product_evidence(product.model_copy(update={"artifact_evidence": artifacts}))
    assert reason in result.blockers and result.provenance_graph is None


@pytest.mark.parametrize(("field", "value", "message", "reason"), [
    ("manifest_sha256", "0" * 64, "manifest hashes disagree", "manifest_sha256_mismatch"),
    ("content_sha256", "0" * 64, "artifact receipt content hash mismatch", "content_sha256_mismatch"),
    ("profile_id", "other.store", "profile_id values disagree", "profile_id_mismatch"),
    ("object_key", "unbound.out", "object_key values disagree", "object_key_mismatch"),
    ("media_type", "text/csv", "artifact read content or producing run mismatch", "media_type_mismatch"),
    ("producing_run_id", "old.run", "artifact read content or producing run mismatch", "producing_run_readback_mismatch"),
    ("content", b"changed-size", "byte size", "content_size_mismatch"),
])
def test_constructor_and_assembly_both_check_checkpoint_readback(product, field, value, message, reason):
    artifacts = list(product.artifact_evidence)
    index = next(i for i, a in enumerate(artifacts) if a.kind.value == "checkpoint_file")
    source = artifacts[index]
    read = source.read_receipt.model_copy(update={field: value})
    with pytest.raises(ValidationError, match=message):
        GaussianDurableArtifactEvidence(kind=source.kind, write_receipt=source.write_receipt, read_receipt=read)
    artifacts[index] = source.model_copy(update={"read_receipt": read})
    result = assemble_gaussian_product_evidence(product.model_copy(update={"artifact_evidence": artifacts}))
    assert f"artifact_{reason}:checkpoint_file" in result.blockers and result.provenance_graph is None


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("conditions", dict(CONDITIONS, temperature_kelvin=0), "temperature_condition_invalid"),
    ("conditions", dict(CONDITIONS, pressure_atm=-1.0), "pressure_condition_invalid"),
    ("conditions", dict(CONDITIONS, pressure_atm=True), "pressure_condition_invalid"),
    ("conditions", {"pressure_atm": 1}, "temperature_condition_missing"),
    ("conditions", ["298.15"], "temperature_condition_missing"),
    ("thermochemistry", {"zero_point_correction_hartree": 0.123}, "thermochemistry_data_incomplete"),
    ("thermochemistry", "invalid", "thermochemistry_data_incomplete"),
    ("thermochemistry", dict(TOTALS, sum_electronic_thermal_gibbs_hartree=True), "thermochemistry_data_incomplete"),
    ("foreign_engine_output", "orca", "gaussian_log_contains_orca_output"),
    ("source_sha256", "0"*64, "parsed_result_log_digest_mismatch"),
])
def test_data_conflicting_with_gate_cannot_qualify(product, field, value, reason):
    product.parsed_result.data[field] = value
    result = assemble_gaussian_product_evidence(product)
    assert reason in result.blockers and result.provenance_graph is None
    if field != "source_sha256":
        gate = gate_gaussian_result("thermochemistry", {"parsed": product.parsed_result.data})
        assert reason in gate["blockers"]


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 10**500])
def test_hand_supplied_extreme_pressure_is_not_finite(product, value):
    data = dict(product.parsed_result.data, conditions=dict(CONDITIONS, pressure_atm=value))
    result = gate_gaussian_result("thermochemistry", {"parsed": data})
    assert "pressure_condition_invalid" in result["blockers"]


@pytest.mark.parametrize(("values", "count", "imaginary", "reason"), [
    ([], 3, 0, "frequency_count_mismatch"),
    ([100, 200, 300], 4, 0, "frequency_count_mismatch"),
    ([True, 200, 300], 3, 0, "frequency_values_invalid_or_nonfinite"),
    (["***", 200, 300], 3, 0, "frequency_values_invalid_or_nonfinite"),
    ([-100, 200, 300], 3, 0, "imaginary_frequency_count_mismatch"),
    ([100, 200, 300], 3, 1, "imaginary_frequency_count_mismatch"),
    ([100] * 12, 13, 2, "imaginary_frequency_count_mismatch"),
    ([-100] + [100] * 11, 30, 0, "imaginary_frequency_count_mismatch"),
])
def test_explicit_modes_must_agree_with_counts(product, values, count, imaginary, reason):
    data = product.parsed_result.data
    data.update(frequencies_cm1=values, frequency_count=count, imaginary_frequency_count=imaginary)
    assert reason in gate_gaussian_result("thermochemistry", {"parsed": data})["blockers"]
    assert reason in assemble_gaussian_product_evidence(product).blockers


@pytest.mark.parametrize("values", [[100] * 12, [-50] + [100] * 29])
def test_preview_allows_unprinted_imaginary_mode(product, values):
    data = product.parsed_result.data
    data.update(frequencies_cm1=values, frequency_count=30, imaginary_frequency_count=1)
    assert not gate_gaussian_result("thermochemistry", {"parsed": data})["blockers"]
    assert not assemble_gaussian_product_evidence(product).blockers
    assert "imaginary_frequency_count_1_expected_0" in gate_gaussian_result("minimum", {"parsed": data})["blockers"]
