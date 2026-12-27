"""Review the actual ordered Direct constraints and semantic model behind a candidate."""

from hashlib import sha256

import pytest
from chem_compute_vasp.production_structure_review import (
    ProductionVaspStructureReviewRequestResolver,
)
from chem_compute_vasp.structure_review_service import StructureReviewServiceError

from chem_compute_core import StructureReviewRequest

from .test_production_structure_review import _ArtifactWriter, _authority_for

_SUBJECT = b"Si\n1\n4 0 0\n1 4 0\n2 0 10\nSi O\n1 1\nSelective dynamics\nDirect\n0 0 0 F F F\n0.5 0.5 0.5 T F F\n"


def _pair(root, candidate):
    subject = root / "POSCAR"
    other = root / "CONTCAR"
    subject.write_bytes(_SUBJECT)
    other.write_bytes(candidate)
    request = StructureReviewRequest(
        request_id="ordered-model",
        engine_family="vasp",
        invocation_kind="manual",
        review_subject_locator=str(subject),
        input_candidate_locator=str(other),
    )
    writer = _ArtifactWriter()
    resolver = ProductionVaspStructureReviewRequestResolver(
        artifact_writer=writer, runtime_fingerprint_sha256="1" * 64
    )
    return request, resolver, writer


@pytest.mark.parametrize(
    "candidate",
    [
        _SUBJECT.replace(b"Si O", b"O Si"),
        _SUBJECT.replace(b"F F F", b"T T T"),
        _SUBJECT.replace(b"T F F", b"F T F"),
        _SUBJECT.replace(b"2 0 10", b"2 0 11"),
        _SUBJECT.replace(b"0.5 0.5 0.5", b"0.5 0.5 0.54"),
        _SUBJECT[:22],
    ],
)
def test_candidate_must_match_before_artifact_writes(tmp_path, candidate):
    request, resolver, writer = _pair(tmp_path, candidate)
    with pytest.raises(StructureReviewServiceError, match="candidate"):
        resolver.resolve(request, _authority_for(request))
    assert not writer.calls


def test_same_structure_new_title_and_stale_runtime(tmp_path):
    alternate = _SUBJECT.replace(b"Si\n", b"Alternate title\n")
    request, resolver, writer = _pair(tmp_path, alternate)
    resolved = resolver.resolve(request, _authority_for(request))
    assert resolved.input_candidate_sha256 == sha256(alternate).hexdigest()
    resolver.verify_current_inputs(resolved)
    changed = ProductionVaspStructureReviewRequestResolver(
        artifact_writer=writer, runtime_fingerprint_sha256="2" * 64
    )
    with pytest.raises(StructureReviewServiceError, match="runtime"):
        changed.verify_current_inputs(resolved)
    assert len(writer.calls) == 2
