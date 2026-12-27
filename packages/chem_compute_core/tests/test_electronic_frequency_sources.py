import hashlib

from _mcp_router_helpers import load_mcp_module


def test_frequency_summary_never_infers_stability_from_configuration(tmp_path):
    parse = load_mcp_module("servers.electronic_post").phonopy_run_and_parse
    args = {"workdir": str(tmp_path), "parse_only": True}
    assert parse(args)["status"] == "missing_output"
    (tmp_path / "phonopy.yaml").write_text("phonopy:\n  version: 2.48.0\n")
    empty = parse(args)
    assert empty["status"] == "missing_frequencies"
    assert empty["summary"]["imaginary_mode_count"] is None
    band = tmp_path / "band.yaml"
    band.write_text("phonon:\n- band:\n  - frequency: -0.23\n  - frequency: 1.3 # mode\n")
    result = parse(args)
    assert result["status"] == "ok"
    summary = result["summary"]
    assert summary["source_sha256"] == hashlib.sha256(band.read_bytes()).hexdigest()
    assert summary["frequency_count"] == 2
    assert summary["imaginary_mode_count"] == 1 and summary["min_frequency"] == -0.23
    assert result["scientifically_qualified"] is False
    mesh = tmp_path / "mesh.yaml"
    mesh.write_text("frequency: 1.4\n")
    assert parse(args)["status"] == "ambiguous_frequency_source"
    chosen = parse(dict(args, frequency_file="mesh.yaml"))
    assert chosen["summary"]["imaginary_mode_count"] == 0
    assert chosen["summary"]["path"] == str(mesh)
    assert parse(dict(args, frequency_file="qpoints.yaml"))["status"] == "missing_output"


def test_frequency_records_reject_partial_or_nonfinite_values(tmp_path):
    parse = load_mcp_module("servers.electronic_post").phonopy_run_and_parse
    args = {"workdir": str(tmp_path), "parse_only": True}
    path = tmp_path / "qpoints.yaml"
    for raw in ["-2.3junk", "1e9999", ".nan", "~", ""]:
        path.write_text(f"# frequency: -4\nfrequency: 1.0\nfrequency: {raw}\n")
        result = parse(args)
        assert result["status"] == "invalid_frequencies"
        assert result["summary"]["imaginary_mode_count"] is None
        assert result["summary"]["min_frequency"] is None
    path.write_text("# frequency: -4\nfrequency: .5\nfrequency: -1.0E-3\n")
    summary = parse(args)["summary"]
    assert summary["frequency_count"] == 2
    assert summary["min_frequency"] == -0.001


def test_failed_probe_does_not_hide_usable_frequency_evidence(tmp_path, monkeypatch):
    post = load_mcp_module("servers.electronic_post")
    (tmp_path / "qpoints.yaml").write_text("frequency: -15.6333023002\n")
    probes = []

    def unavailable(args):
        probes.append(args["args"])
        return {"status": "failed", "exit_code": 2}

    monkeypatch.setattr(post, "electronic_run_tool", unavailable)
    result = post.phonopy_run_and_parse({"workdir": str(tmp_path)})
    assert probes == [["--help"]]
    assert result["status"] == "partial"
    assert result["run_result"]["status"] == "failed"
    assert result["summary"]["imaginary_mode_count"] == 1
    result = post.phonopy_run_and_parse({"workdir": str(tmp_path), "parse_only": True})
    assert len(probes) == 1 and result["status"] == "ok" and result["run_result"] is None
