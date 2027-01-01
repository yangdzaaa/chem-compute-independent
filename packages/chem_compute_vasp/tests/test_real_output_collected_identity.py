"""Keep original collected receipts when parsing real-directory VASP bytes."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import pytest
from chem_compute_core.contracts import ArtifactReceipt, ArtifactRole, ClaimEligibility, GateStatus
from chem_compute_vasp.parse import VaspRealOutputDirectoryRequest, parse_vasp_real_output_directory

FIXTURES = Path(__file__).with_name("fixtures")


@pytest.fixture
def collected_case(tmp_path):
    files = {
        "OUTCAR": "outcar_minimal_converged.txt",
        "vasprun.xml": "vasprun_minimal_converged.xml",
        "CONTCAR": "contcar_minimal_converged.txt",
        "POSCAR": "contcar_minimal_converged.txt",
    }
    artifacts = {}
    for filename, fixture in files.items():
        content = (FIXTURES / fixture).read_bytes()
        (tmp_path / filename).write_bytes(content)
        artifacts[filename] = ArtifactReceipt(
            artifact_id=f"artifact.original.RUN.{filename}",
            uri=f"ssh://original.invalid/original/run/{filename}",
            sha256=sha256(content).hexdigest(),
            byte_size=len(content),
            media_type="application/octet-stream",
            role=ArtifactRole.INPUT if filename == "POSCAR" else ArtifactRole.RAW_OUTPUT,
            producer_ref="producer.original",
            producing_run_id="run.collected.source",
        )
    request = VaspRealOutputDirectoryRequest(
        task_id="task.collected.source",
        run_label="run.collected.source",
        output_directory=str(tmp_path),
        expected_contcar_sha256=artifacts["CONTCAR"].sha256,
        expected_poscar_sha256=artifacts["POSCAR"].sha256,
        expected_atom_count=3,
        execution_evidence_ref="collection.original.source",
    )
    return request, artifacts


@pytest.mark.parametrize("input_role", [ArtifactRole.INPUT, ArtifactRole.RENDERED_INPUT])
def test_real_parser_preserves_exact_collected_receipts_and_original_structure_hashes(
    collected_case, input_role
):
    request, artifacts = collected_case
    artifacts["POSCAR"].role = input_role
    package = parse_vasp_real_output_directory(request, collected_artifacts=artifacts)

    assert package.parser_quality_gate.status is GateStatus.PASS
    assert package.artifact_receipts == list(artifacts.values())
    assert package.parsed_result.artifact_refs == [item.artifact_id for item in artifacts.values()]
    assert package.parser_receipt is not None
    assert {ref.ref_id for ref in package.parser_receipt.artifact_refs} == {
        item.artifact_id for item in artifacts.values()
    }
    assert package.parsed_result.data["structure_hashes"] == {
        "poscar_sha256": artifacts["POSCAR"].sha256,
        "contcar_sha256": artifacts["CONTCAR"].sha256,
    }
    assert set(package.parsed_result.data["file_manifest"]) == set(artifacts)
    assert package.canonical_execution_chain is None
    assert package.claim_eligibility_ceiling is ClaimEligibility.ENGINEERING_VALIDATION
    assert all(
        item is not artifacts[name]
        for name, item in zip(artifacts, package.artifact_receipts, strict=True)
    )


def test_unbound_parser_receipt_is_stable_for_complete_force_fixture(collected_case):
    request, _ = collected_case
    package = parse_vasp_real_output_directory(request)
    assert package.parser_quality_gate.status is GateStatus.PASS
    assert "outcar_active_max_force_ev_per_ang" in package.parsed_result.data["force_summary"]
    parsed = package.parsed_result.model_dump(mode="json")

    def digest():
        return sha256(json.dumps(parsed, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    assert digest() == "9ef9035b85c82aca2d4c7905edd8116f7417a4ba444102be81322698d4a4b840"
    receipt = package.parser_receipt
    assert receipt.ref().ref_id == (
        "parser-receipt.0dc849fbf445436b6ddd4fe62996f427ab19eb44813b0371e4877a1b303f2b31"
    )
    # Exposing the lattice for per-area comparisons changes the parsed result
    # and its receipt. Verify the entire immediately preceding payload as well.
    assert parsed["data"]["contcar_summary"].pop("lattice_angstrom") == [
        [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0],
    ]
    assert digest() == "894f50cb2af6c2459e730502c030a8e1acb413a28633aadea536f95d6b255f13"
    previous = receipt.from_parsed_result(
        engine=receipt.engine, parsed_result=package.parsed_result.model_validate(parsed),
        artifact_refs=receipt.artifact_refs, source_artifacts=package.artifact_receipts,
        evidence_ref=receipt.evidence_ref, gate_ref=receipt.gate_ref, provenance_ref=receipt.provenance_ref,
        evidence_level=receipt.evidence_level, claim_eligibility_ceiling=receipt.claim_eligibility_ceiling,
        status=receipt.status, limitations=receipt.limitations,
    )
    assert previous.model_validate_json(previous.model_dump_json(), strict=True) == previous
    assert previous.ref().ref_id == (
        "parser-receipt.0af31d603703a647ec6aad16733034dbe7bfe07dfac28f20c26283d16c6636b8"
    )
    # Only the three new source fields differ from the original receipt's payload.
    assert parsed["data"]["outcar_summary"].pop("ionic_energy_records") == {}
    assert parsed["data"]["vasprun_summary"].pop("calculation_count") == 1
    assert parsed["data"]["vasprun_summary"].pop("generator_version") is None
    assert digest() == "1a6224499cfe2853652aedc70becba3ea0cf25df33129edae6d58f2bbcfe5005"


def test_source_identity_changes_parser_digest_without_changing_numeric_results(collected_case):
    request, artifacts = collected_case
    original = parse_vasp_real_output_directory(request, collected_artifacts=artifacts)
    changed = dict(artifacts)
    changed["OUTCAR"] = artifacts["OUTCAR"].model_copy(update={"artifact_id": "new.OUTCAR"})
    reparsed = parse_vasp_real_output_directory(request, collected_artifacts=changed)
    assert (
        original.parsed_result.data["energy_summary"]
        == reparsed.parsed_result.data["energy_summary"]
    )
    assert original.parser_receipt.ref() != reparsed.parser_receipt.ref()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "0" * 64),
        ("sha256", b"0" * 64),
        ("byte_size", 0),
        ("byte_size", True),
        ("byte_size", 1.0),
        ("byte_size", "1"),
        ("producing_run_id", "foreign.run"),
        ("producing_run_id", None),
        ("role", ArtifactRole.INPUT),
        ("role", "invalid-role"),
        ("uri", "ssh://original.invalid/run/POSCAR"),
        ("artifact_id", ""),
        ("artifact_id", b"copied.OUTCAR"),
        ("media_type", ""),
    ],
)
def test_copied_receipt_cannot_bypass_source_bytes_types_or_roles(collected_case, field, value):
    request, artifacts = collected_case
    artifacts["OUTCAR"] = artifacts["OUTCAR"].model_copy(update={field: value})
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "wrong_key", "duplicate_id", "wrong_poscar_role"]
)
def test_collected_receipts_exactly_cover_parser_files(collected_case, fault):
    request, artifacts = collected_case
    if fault == "missing":
        artifacts.pop("OUTCAR")
    elif fault == "extra":
        artifacts["INCAR"] = artifacts["POSCAR"].model_copy(
            update={"artifact_id": "original.INCAR", "uri": "ssh://original.invalid/run/INCAR"}
        )
    elif fault == "wrong_key":
        artifacts["outcar"] = artifacts.pop("OUTCAR")
    elif fault == "duplicate_id":
        artifacts["CONTCAR"] = artifacts["CONTCAR"].model_copy(
            update={"artifact_id": artifacts["POSCAR"].artifact_id}
        )
    else:
        artifacts["POSCAR"] = artifacts["POSCAR"].model_copy(update={"role": ArtifactRole.LOG})
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)


@pytest.mark.parametrize("filename", ["OUTCAR", "vasprun.xml", "CONTCAR", "POSCAR"])
def test_actual_read_bytes_cannot_replace_collected_bytes(collected_case, filename):
    request, artifacts = collected_case
    path = Path(request.output_directory) / filename
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)


def test_optional_poscar_receipt_must_match_whether_parser_reads_it(collected_case):
    request, artifacts = collected_case
    (Path(request.output_directory) / "POSCAR").unlink()
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)
    artifacts.pop("POSCAR")
    package = parse_vasp_real_output_directory(request, collected_artifacts=artifacts)
    assert package.parser_quality_gate.status is GateStatus.BLOCKED
    assert "POSCAR" not in package.parsed_result.data["file_manifest"]
    assert package.artifact_receipts == list(artifacts.values())


def test_zero_byte_original_output_is_retained_with_a_blocked_parser_gate(collected_case):
    request, artifacts = collected_case
    (Path(request.output_directory) / "OUTCAR").write_bytes(b"")
    artifacts["OUTCAR"] = artifacts["OUTCAR"].model_copy(
        update={"sha256": sha256(b"").hexdigest(), "byte_size": 0}
    )
    package = parse_vasp_real_output_directory(request, collected_artifacts=artifacts)
    assert package.parser_quality_gate.status is GateStatus.BLOCKED
    assert package.artifact_receipts[0] == artifacts["OUTCAR"]
    assert package.artifact_receipts[0].byte_size == 0


@pytest.mark.parametrize("kind", ["file", "root", "ancestor"])
def test_bound_parser_refuses_symbolic_links(collected_case, tmp_path, kind):
    request, artifacts = collected_case
    root = Path(request.output_directory)
    if kind == "file":
        path = root / "OUTCAR"
        actual = root / "OUTCAR.actual"
        path.rename(actual)
        path.symlink_to(actual)
    else:
        link = tmp_path.parent / f"{tmp_path.name}.link"
        link.symlink_to(root if kind == "root" else root.parent, target_is_directory=True)
        request = request.model_copy(
            update={"output_directory": str(link if kind == "root" else link / root.name)}
        )
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)


def test_missing_required_file_is_refused_even_with_matching_receipt_mapping(collected_case):
    request, artifacts = collected_case
    (Path(request.output_directory) / "vasprun.xml").unlink()
    artifacts.pop("vasprun.xml")
    with pytest.raises(ValueError):
        parse_vasp_real_output_directory(request, collected_artifacts=artifacts)
