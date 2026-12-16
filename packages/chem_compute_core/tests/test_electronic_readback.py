import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module
from test_electronic_sites import joined_inputs


@pytest.mark.parametrize(
    ("name", "filename", "content"),
    [
        ("bader", "ACF.dat", "1 0 0 0 1.0\nVACUUM CHARGE: 0\nNUMBER OF ELECTRONS: 1.0\n"),
        ("critic2", "critic2.out", "BCP rho 0.1\n"),
        ("lobster", "lobsterout", "LOBSTER finished\n"),
    ],
)
def test_native_postprocess_rejects_stale_output(tmp_path, monkeypatch, name, filename, content):
    module = load_mcp_module("servers.electronic_post")
    target = getattr(module, f"{name}_run_and_parse")
    output = tmp_path / filename
    output.write_text(content)
    args = {"workdir": str(tmp_path)}
    monkeypatch.setattr(module, "electronic_run_tool", lambda args: {"status": "failed"})
    assert target(args)["status"] == "failed"
    monkeypatch.setattr(module, "electronic_run_tool", lambda args: {"status": "completed"})
    assert target(args)["status"] == "missing_output"

    def write_output(args):
        output.write_text(content)
        return {"status": "completed"}

    monkeypatch.setattr(module, "electronic_run_tool", write_output)
    assert target(args)["status"] == "ok"


def test_bader_imbalanced_summary_isolated(tmp_path):
    args = joined_inputs(tmp_path)
    with (tmp_path / "2" / "ACF.dat").open("a") as stream:
        stream.write("VACUUM CHARGE: 0\nNUMBER OF ELECTRONS: 100\n")
    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert result["dataset"]["sources"]["2"]["issues"]["bader"] == "bader_electron_balance_mismatch"
    assert result["dataset"]["rows"][0]["metal.bader_net"] == 0.5
    assert result["dataset"]["csv"] is None


def test_cross_process_readback(tmp_path, monkeypatch):
    import csv
    import io
    import os

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from test_electronic_survey import optical_inputs

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    args = optical_inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True

    def read():
        server = start_mcp_server("electronic-post")
        try:
            initialize_mcp(server)
            return call_mcp_tool(server, "sumo_band_dos_render", args, 4)
        finally:
            server.kill()
            server.wait()

    first = read()
    ds = first["dataset"]
    cols = ds["feature_columns"]
    assert len(cols) == 23
    rows = list(csv.DictReader(io.StringIO(ds["observations_csv"])))
    assert len(rows) == 4 * len(cols)
    for i, key in enumerate(ds["samples"]):
        src = ds["sources"][key]
        for j, name in enumerate(cols):
            record = rows[i * len(cols) + j]
            assert (record["sample_id"], record["task_id"], record["feature"]) == (
                key,
                src["task_id"],
                name,
            )
            assert record["unit"] == ds["feature_units"][name]
            assert record["source"] == ds["feature_source"][name]
            assert record["source_sha256"] in [src["source_sha256"], *src["hashes"].values()]
            assert float(record["value"]) == ds["rows"][i][name]
    hot = read()
    assert hot["dataset"] == ds
    hits = hot["dataset_summary"]["disk_hits"]
    path = tmp_path / "2" / "slab"
    original = path.read_bytes()
    stat = path.stat()
    changed = original.replace(b"1 0 0", b"2 0 0", 1)
    assert changed != original
    path.write_bytes(changed)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    equivalent = read()
    assert equivalent["dataset_summary"]["disk_hits"] == hits - 1
    assert equivalent["dataset"]["csv"] == ds["csv"]
    path.write_bytes(original.replace(b"\n8\n", b"\n7\n"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size
    assert path.stat().st_mtime_ns == stat.st_mtime_ns
    damaged = read()
    assert damaged["dataset_summary"]["disk_hits"] == hits - 1
    assert damaged["dataset"]["csv"] is None
    path.write_bytes(original)
    xml = tmp_path / "3.xml"
    full = xml.read_bytes()
    xml.write_bytes(full[:-22])
    broken = read()
    assert broken["errors"][0]["reason"] == "source_hash_mismatch"
    assert broken["dataset"]["csv"] is None
    xml.write_bytes(full)
    restored = read()
    assert restored["dataset"] == ds
    assert restored["dataset_summary"]["disk_hits"] == hits


def test_nonuniform_cross_fermi():
    import numpy as np
    from chem_compute_vasp.electronic_descriptors import moments
    from scipy.integrate import quad

    x = np.array([-2.0, -0.8, -0.1, 0.3, 1.7])
    y = np.array([0.0, 4.0, 2.0, 1.0, 3.0])
    for bounds in ((-1.23, 0.76), (-2.0, 1.7), (-0.4, 0.1)):
        a, b, c = [
            quad(lambda t, k=k: t**k * np.interp(t, x, y), *bounds, points=x)[0] for k in range(3)
        ]
        assert moments(x, y, bounds) == pytest.approx(
            (a, b / a, (c / a - (b / a) ** 2) ** 0.5), abs=1e-10
        )


@pytest.mark.parametrize("stream", [True, False])
def test_duplicate_spins(tmp_path, stream):
    args = joined_inputs(tmp_path)
    if stream:
        args["dataset"]["spectra"] = {"limit": 10}
    for sample, section in zip(args["dos_batch"]["samples"][:2], ("total", "partial"), strict=True):
        path = tmp_path / sample["path"]
        xml = path.read_text()
        start = xml.index('<set comment="spin 1">', xml.index(f"<{section}>"))
        end = xml.index("</set>", start) + len("</set>")
        path.write_text(xml[:end] + xml[start:end].replace("0 1", "0 9") + xml[end:])
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert result["errors"][0]["reason"] == "duplicate_total_spin"
    row = next(r for r in result["rows"] if r["id"] == "2" and r["site"] == "metal")
    assert row["missing"] == ["duplicate_projection_spin"]
    assert result["dataset"]["rows"][1]["dos.cell.total.unpolarized.states"] > 0
    assert not result["dataset"]["csv"]


def test_spin_grid(tmp_path):
    args = joined_inputs(tmp_path)
    sample = args["dos_batch"]["samples"][0]
    path = tmp_path / sample["path"]
    text = path.read_text().replace('name="ISPIN">1', 'name="ISPIN">2')
    text = text.replace(
        "</set></set></array></total>",
        '</set><set comment="spin 2"><r>-1 1 0</r><r>0.3 1 1</r><r>1 1 2</r></set></set></array></total>',
    )
    path.write_text(text)
    sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert data["errors"][0]["reason"] == "spin_energy_grid_mismatch"


@pytest.mark.parametrize("stream", [True, False])
def test_bad_dos_isolation(tmp_path, stream):
    args = joined_inputs(tmp_path)
    if stream:
        args["dataset"]["spectra"] = {"limit": 10}
    for sample in args["dos_batch"]["samples"][:3]:
        path = tmp_path / sample["path"]
        xml = path.read_text()
        if sample["id"] == "1":
            xml = xml[: xml.index("<dos>")] + xml[xml.index("</dos>") + 6 :]
        elif sample["id"] == "2":
            xml = xml.replace("<r>-1 1</r>", "<r>0.5 1</r>", 1)
        else:
            xml = xml.replace("<r>0 1</r>", "<r>0.01 1</r>", 1)
        path.write_text(xml)
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert data["errors"][0]["reason"] == "total_dos_missing"
    assert data["dataset"]["rows"][3]["metal.bader_net"] == 0.5
    assert not data["dataset"]["csv"]
    for key in ("2", "3"):
        row = next(r for r in data["rows"] if r["id"] == key and r["site"] == "metal")
        assert row["missing"] == ["projection_energy_grid_mismatch"]
        assert data["dataset"]["rows"][int(key) - 1]["dos.cell.total.unpolarized.states"] > 0
