"""Raw electronic iterations remain observations, including before the first ionic step."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from chem_compute_core.contracts import ArtifactReceipt

from chem_compute_vasp import oszicar_electronic as electronic

HEADER = " N E dE d eps ncg rms rms(c)\n"


def artifact(tmp_path, text):
    p = tmp_path / "OSZICAR"
    p.write_text(text)
    return ArtifactReceipt(
        artifact_id="oszicar",
        uri=str(p),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        byte_size=p.stat().st_size,
        media_type="text/plain",
        role="output",
    )


def test_actual_parser_exposes_electronic_cycle_before_any_ionic_summary(tmp_path):
    source = artifact(
        tmp_path, HEADER + "DAV: 1 -12.1 -1.2 -0.3 16 0.2\nRMM: 2 -12.15 -0.05 -0.02 8 0.01 0.001\n"
    )
    before = deepcopy(source.model_dump())
    value = electronic.parse_oszicar_electronic_history(source)
    assert value["status"] == "available"
    assert value["source_sha256"] == source.sha256
    assert value["schema_version"] == "chem.compute.vasp.oszicar-electronic.v1"
    assert value["upstream_versions"]["pymatgen-core"]
    rows = value["cycles"][0]["steps"]
    assert rows[0] == {
        "N": 1,
        "E": -12.1,
        "dE": -1.2,
        "deps": -0.3,
        "ncg": 16.0,
        "rms": 0.2,
        "rms(c)": None,
    }
    assert rows[1]["N"] == 2 and rows[1]["rms(c)"] == 0.001
    assert value["cycle_count"] == 1 and value["electronic_step_count"] == 2
    assert value["scientific_qualification"] == "not_evaluated"
    assert source.model_dump() == before


def test_cycles_and_original_iteration_numbers_are_not_renumbered(tmp_path):
    source = artifact(
        tmp_path,
        HEADER
        + "DAV: 1 -1 -1 -1 4 1\nDAV: 3 -2 -1 -1 4 1\n 1 F= -2 E0= -2 d E = -2\n"
        + HEADER
        + "DAV: 1 -3 -1 -1 4 1\n",
    )
    value = electronic.parse_oszicar_electronic_history(source)
    assert [[r["N"] for r in c["steps"]] for c in value["cycles"]] == [[1, 3], [1]]
    assert [c["record_index"] for c in value["cycles"]] == [1, 2]


def test_nonfinite_and_missing_values_remain_json_null(tmp_path):
    source = artifact(tmp_path, HEADER + "DAV: 1 NaN -- -Inf 1 NaN\n")
    value = electronic.parse_oszicar_electronic_history(source)
    assert value["cycles"][0]["steps"][0]["E"] is None
    assert value["cycles"][0]["steps"][0]["dE"] is None
    assert value["cycles"][0]["steps"][0]["deps"] is None
    json.dumps(value, allow_nan=False)


@pytest.mark.parametrize(
    "text", ["", "DAV: 1 -1 -1 -1 4 1\n", HEADER + "DAV: 1 -1 -1 -1 4 1 1 unexpected\n"]
)
def test_unsupported_or_empty_output_is_explicit_not_a_successful_history(tmp_path, text):
    with pytest.raises(ValueError, match="vasp_electronic_"):
        electronic.parse_oszicar_electronic_history(artifact(tmp_path, text))


def test_input_hash_and_after_parse_identity_are_verified(tmp_path, monkeypatch):
    source = artifact(tmp_path, HEADER + "DAV: 1 -1 -1 -1 4 1\n")

    def changed(path):
        path.write_text(HEADER + "DAV: 1 -2 -1 -1 4 1\n")
        return SimpleNamespace(electronic_steps=[[{"N": 1, "E": -1}]])

    monkeypatch.setattr(electronic, "_load_oszicar", changed)
    with pytest.raises(ValueError, match="artifact_"):
        electronic.parse_oszicar_electronic_history(source)


def test_capacity_and_compression_rejected_before_upstream_load(tmp_path, monkeypatch):
    source = artifact(tmp_path, HEADER + "DAV: 1 -1 -1 -1 4 1\n")
    monkeypatch.setattr(electronic, "_load_oszicar", lambda _: pytest.fail("must not parse"))
    for bad in [
        source.model_copy(update={"byte_size": 8_000_001}),
        source.model_copy(update={"uri": source.uri + ".gz"}),
    ]:
        with pytest.raises(ValueError, match="vasp_electronic_"):
            electronic.parse_oszicar_electronic_history(bad)


def test_record_budget_and_optional_library_failure_are_explicit(tmp_path, monkeypatch):
    source = artifact(tmp_path, HEADER + "DAV: 1 -1 -1 -1 4 1\n")
    monkeypatch.setattr(
        electronic,
        "_load_oszicar",
        lambda _: SimpleNamespace(electronic_steps=[[{"N": 1}] * 100001]),
    )
    with pytest.raises(ValueError, match="vasp_electronic_record_limit"):
        electronic.parse_oszicar_electronic_history(source)

    def missing(_):
        raise ImportError("pymatgen")

    monkeypatch.setattr(electronic, "_load_oszicar", missing)
    with pytest.raises(ValueError, match="vasp_electronic_modeling_dependency_required"):
        electronic.parse_oszicar_electronic_history(source)


def test_compact_cycle_end_scan_checks_mutation_and_preserves_missing_iterations(tmp_path, monkeypatch):
    source = artifact(tmp_path, HEADER + "DAV: 1 -1 -1 -1 4 1\n")
    path = Path(source.uri)
    groups = [[], [{"N": 1}, {"N": 2}], [{"N": 0}], [{"N": True}], [{}]]
    monkeypatch.setattr(electronic, "_load_oszicar", lambda _: SimpleNamespace(electronic_steps=groups))
    blocks = []
    result = electronic.scan_cycle_ends(path, blocks.append)
    assert result == {"source_sha256": source.sha256, "_cycle_ends": [2, None, None, None]}
    assert "".join(blocks) == path.read_text()

    def changed(path):
        path.write_text(path.read_text().replace(" -1 ", " -2 "))
        return SimpleNamespace(electronic_steps=groups)

    monkeypatch.setattr(electronic, "_load_oszicar", changed)
    result = electronic.scan_cycle_ends(path, blocks.append)
    assert result == {"reason": "artifact_hash_mismatch_or_source_changed"}


def test_pending_cga_agrees_with_native_history_across_append_and_restart(tmp_path, monkeypatch):
    from .test_relaxation_segments import _call

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    path = tmp_path / "OSZICAR"
    path.write_text(HEADER + "DAV: 1 -1 -1 -1 4 1\n 1 F= -1 E0= -1 d E = -1\n")

    def read(**options):
        return _call("vasp_parse_oszicar", path=str(path), **options)

    live = {"incremental": True, "persistent_cursor": True}
    assert read(**live)["electronic_step_count"] == 1
    with path.open("a") as stream:
        stream.write(" CGA: 1 -1.1 -0.1 -0.2 4 0.1")
    pending = read(**live)
    assert pending["status"] == "partial" and pending["pending_electronic_steps"] == 0
    with path.open("a") as stream:
        stream.write("\n")
    update = read(**live)
    assert update["read_strategy"] == "append"
    full = read()
    assert full["electronic_history"]["electronic_step_count"] == 2
    for result in (update, full):
        assert result["pending_electronic_steps"] == 1
        assert result["electronic_step_count"] == 2
        assert result["last_electronic_step"]["delta_energy_ev"] == pytest.approx(-0.1)
    assert read(**live)["bytes_read"] == 0
    with path.open("a") as stream:
        stream.write(" 1 F= -1.1 E0= -1.1 d E = -.1\n")
    restarted = read(**live)
    assert restarted["segment"] == 2 and restarted["electronic_step_count"] == 1
    assert restarted["pending_electronic_steps"] == 0
    path.write_text("DAV: 1 -2 -1 -1 4 1\n")
    assert read(**live)["read_strategy"] == "rescan"
    assert read(**live)["last_free_energy"] is None


def test_full_mcp_streams_once_before_native_parse_and_rechecks_after(tmp_path, monkeypatch):
    from .test_relaxation_segments import _call

    source = artifact(tmp_path, HEADER + "DAV: 1 -1 -1 -1 4 1\n 1 F= -1 E0= -1 d E = -1\n")
    expected = electronic.parse_oszicar_electronic_history(source)
    events = []
    read_bytes, verify, parse = Path.read_bytes, electronic.verify_artifact_file, electronic._load_oszicar

    def prohibit_full_copy(path):
        assert path != Path(source.uri)
        return read_bytes(path)

    def observe_verify(receipt):
        events.append("verify")
        return verify(receipt)

    def observe_parse(path):
        events.append("native")
        return parse(path)

    monkeypatch.setattr(Path, "read_bytes", prohibit_full_copy)
    monkeypatch.setattr(electronic, "verify_artifact_file", observe_verify)
    monkeypatch.setattr(electronic, "_load_oszicar", observe_parse)
    result = _call("vasp_parse_oszicar", path=source.uri)
    assert events == ["native", "verify"]
    assert result["electronic_history"] == expected
    assert result["last_free_energy"] == -1

    def changing_file(path):
        data = parse(path)
        path.write_text(path.read_text().replace("-1", "-2"))
        return data

    monkeypatch.setattr(electronic, "_load_oszicar", changing_file)
    changed = _call("vasp_parse_oszicar", path=source.uri)
    assert changed["electronic_history"] == {
        "reason": "artifact_hash_mismatch_or_source_changed",
        "schema_version": electronic.OSZICAR_ELECTRONIC_CONTRACT,
        "cycles": [], "status": "unavailable",
    }


def test_oversize_line_fallback_discards_partial_counts(tmp_path):
    from .test_relaxation_segments import _call

    source = artifact(
        tmp_path, HEADER + " 1 F= -1 E0= -1 d E = -1\n" + " \n" * 65536
        + " " * 131073 + "\n 2 F= -2 E0= -2 d E = -1\n",
    )
    result = _call("vasp_parse_oszicar", path=source.uri)
    assert result["ionic_step_count"] == 2 and result["last_free_energy"] == -2
    assert result["electronic_history"]["status"] == "unavailable"
