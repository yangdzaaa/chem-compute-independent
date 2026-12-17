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


def test_ddec6_native_adapter_through_mcp(tmp_path):
    import os
    import sys

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    if os.name == "nt":
        pytest.skip("Fixture uses a POSIX executable script")
    program = tmp_path / "chargemol-fixture"
    filename = "DDEC6_even_tempered_net_atomic_charges.xyz"
    program.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import sys\n"
        'mode = Path("job_control.txt").read_text()\n'
        'if mode == "fail":\n'
        "    sys.exit(2)\n"
        f"Path({filename!r}).write_text('2\\nfixture\\nFe 4 0 0 0.25\\nO 2 2 2 -0.25\\n')\n"
    )
    program.chmod(0o700)
    server = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_COMMAND_CHARGEMOL": str(program),
        },
    )

    def invoke(tool, **kwargs):
        response = call_mcp_tool(
            server,
            "chem_compute_call_tool",
            {
                "server": "electronic-post",
                "tool": tool,
                "arguments": kwargs,
            },
            4,
        )
        assert response["result"] is not None, response.get("error")
        return response["result"]

    try:
        initialize_mcp(server)
        schema = call_mcp_tool(
            server,
            "chem_compute_list_tools",
            {
                "server": "electronic-post",
                "tool": "ddec6_run_and_parse",
                "detail": "full",
            },
            3,
        )
        assert schema["tools"][0]["inputSchema"]["properties"]["parse_only"]["default"] is True
        assert invoke("electronic_post_profile")["available_commands"]["chargemol"] == str(program)
        request = dict(
            workdir=str(tmp_path), parse_only=False, expected_charge_e=0, charge_tolerance_e=0.01
        )
        assert invoke("ddec6_run_and_parse", **request)["reason"] == "ddec6_input_missing"
        for needed in ("CHGCAR", "AECCAR2", "POTCAR"):
            (tmp_path / needed).write_text("fixture")
        (tmp_path / "POSCAR").write_text(
            "test\n1\n4 0 0\n0 4 0\n0 0 4\nFe O\n1 1\nDirect\n0 0 0\n.5 .5 .5\n"
        )
        script = tmp_path / "job_control.txt"
        script.write_text("run")
        parsed = invoke("ddec6_run_and_parse", **request)
        assert parsed["status"] == "ok"
        assert parsed["summary"]["geometry_status"] == "matched"
        assert parsed["summary"]["charge_residual_e"] == 0
        script.write_text("fail")
        failed = invoke("ddec6_run_and_parse", **request)
        assert failed["status"] == "failed" and not failed["summary"]["exists"]
        parsed = invoke(
            "ddec6_run_and_parse", **dict(request, parse_only=True, expected_charge_e=1)
        )
        assert parsed["status"] == "partial"
        assert parsed["summary"]["charge_balance_status"] == "inconsistent"
        output = tmp_path / filename
        output.write_text(output.read_text().replace("0.25", "NaN", 1))
        assert (
            invoke("ddec6_run_and_parse", **dict(request, parse_only=True))["reason"]
            == "nonfinite_ddec_atom"
        )
    finally:
        server.kill()
        server.wait()


def test_cross_process_readback(tmp_path, monkeypatch):
    import csv
    import io
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from test_electronic_survey import optical_inputs

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    args = optical_inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True

    def read(barrier=None):
        server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
        try:
            initialize_mcp(server)
            assert "electronic-post" in call_mcp_tool(
                server, "chem_compute_list_servers", {"compact": True}, 2
            )["servers"]
            schema = call_mcp_tool(server, "chem_compute_list_tools", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
            }, 3)
            assert "persistent_cache" in schema["tools"][0]["inputSchema"]["properties"]["dos_batch"]["properties"]
            if barrier:
                barrier.wait(timeout=20)
            call = call_mcp_tool(server, "chem_compute_call_tool", {
                "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
            }, 4)
            assert call["handler_executed"], call["error"]
            return call["result"]
        finally:
            server.kill()
            server.wait()

    barrier = Barrier(2)
    with ThreadPoolExecutor(2) as executor:
        p1, p2 = [executor.submit(read, barrier) for _ in range(2)]
        first, second = p1.result(timeout=45), p2.result(timeout=45)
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
    assert second["dataset"] == ds
    assert sum(reply["dataset_summary"]["disk_hits"] for reply in (first, second)) == hits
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


def test_persistent_cache_recovers_interrupted_writer(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys
    from pathlib import Path

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    cache = load_mcp_module("servers.electronic_cache").ElectronicCache()
    script = """
import sys, time
sys.path.insert(0, sys.argv[1])
from servers.electronic_cache import ElectronicCache
def interrupted():
    print("locked", flush=True)
    time.sleep(30)
    raise RuntimeError("interruption injection failed")
ElectronicCache().get(["interrupted"], interrupted)
"""
    router = Path(__file__).resolve().parents[3] / "tools" / "mcp"
    with subprocess.Popen(
        [sys.executable, "-c", script, str(router)],
        stdout=subprocess.PIPE, env=os.environ,
    ) as proc:
        try:
            assert proc.stdout.readline().strip() == b"locked"
            assert not list(cache.directory.glob("*.json"))
        finally:
            proc.kill()
            proc.wait(timeout=10)
    value = '{"recovered": true}'
    assert cache.get(["interrupted"], lambda: value) == value
    (entry,) = cache.directory.glob("*.json")
    entry.write_text('{"json":')
    assert cache.get(["interrupted"], lambda: value) == value
    assert cache.get(["interrupted"], lambda: pytest.fail("valid entry was recomputed")) == value
    payload = entry.read_bytes()
    stat = entry.stat()
    entry.write_bytes(payload.replace(b"recovered", b"incorrect"))
    os.utime(entry, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert entry.stat().st_size == stat.st_size
    writes = []

    def recover():
        writes.append(value)
        return value

    assert cache.get(["interrupted"], recover) == value
    assert writes == [value]
    assert cache.get(["interrupted"], lambda: pytest.fail("valid entry was recomputed")) == value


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
    # A single analytic linear spectrum crosses multiple quadrature blocks.
    axis = 4 * (np.linspace(0, 1, 8201) ** 1.3) - 2
    density = 2 + 0.5 * axis
    assert moments(axis, density, [-1, 1]) == pytest.approx(
        (4, 1 / 12, np.sqrt(1 / 3 - (1 / 12) ** 2)), abs=1e-11
    )


def test_concurrent_incremental_hash_checks_revision_once(tmp_path, monkeypatch):
    import hashlib
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from chem_compute_vasp.electronic_descriptors import verified_file

    source = tmp_path / "projection.xml"
    source.write_bytes(b"old")
    first = source.stat()
    sample = {"path": source.name, "source_sha256": hashlib.sha256(b"old").hexdigest()}
    checks = []
    original = hashlib.file_digest

    def hash_file(stream, algorithm):
        checks.append(stream.name)
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", hash_file)
    barrier = Barrier(4)

    def read():
        barrier.wait(timeout=5)
        return verified_file(tmp_path, sample, incremental=True)

    with ThreadPoolExecutor(4) as workers:
        observations = [workers.submit(read) for _ in range(4)]
        assert len({job.result(timeout=10) for job in observations}) == 1
    assert checks == [str(source)]
    source.write_bytes(b"new")
    os.utime(source, ns=(first.st_atime_ns, first.st_mtime_ns))
    with pytest.raises(ValueError, match="source_hash_mismatch"):
        verified_file(tmp_path, sample, incremental=True)
    assert checks == [str(source)] * 2


def test_persistent_dos_selection_reuses_existing_atoms(tmp_path, monkeypatch):
    import gzip

    from chem_compute_vasp.electronic_descriptors import dos_batch

    from chem_compute_vasp import electronic_bands

    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    args = joined_inputs(tmp_path)["dos_batch"]
    args["samples"] = args["samples"][:1]
    sample = args["samples"][0]
    path = tmp_path / sample["path"]
    compressed = path.with_suffix(".xml.gz")
    original = gzip.compress(path.read_bytes(), mtime=0)
    compressed.write_bytes(original)
    sample.update(path=compressed.name, source_sha256=hashlib.sha256(original).hexdigest())
    seen = []
    read = electronic_bands.read_site_dos

    def record(path, sample, selections):
        seen.append([(selection["site"], selection.get("atoms")) for selection in selections])
        return read(path, sample, selections)

    monkeypatch.setattr(electronic_bands, "read_site_dos", record)
    cache_type = load_mcp_module("servers.electronic_cache").ElectronicCache
    reused = []
    first = dos_batch(tmp_path, args, cache=cache_type(), reuse=reused)
    assert len(seen) == 1
    assert reused == []
    assert dos_batch(tmp_path, args, cache=cache_type(), reuse=reused) == first
    assert reused == [args["samples"][0]["id"]]
    seen.clear()
    new_selection = {"site": "second", "orbital": "s", "atoms": [2]}
    args["selections"] = [new_selection, *args["selections"]]
    result = dos_batch(tmp_path, args, cache=cache_type())
    assert seen == [[("second", [2])]]
    assert result["rows"][1:] == first["rows"]
    assert result == dos_batch(tmp_path, args)
    seen.clear()
    args["selections"].append({"site": "second", "orbital": "d", "atoms": [2]})
    extended = dos_batch(tmp_path, args, cache=cache_type())
    assert seen == [[("second", [2])]]
    assert extended["rows"][:-1] == result["rows"]
    assert extended == dos_batch(tmp_path, args)
    seen.clear()
    args.update(window_ev=[-0.25, 0.25], curves=True)
    remapped = dos_batch(tmp_path, args, cache=cache_type())
    assert seen == []
    assert remapped == dos_batch(tmp_path, args)
    compressed.write_bytes(original + gzip.compress(b"<modeling>", mtime=0))
    assert dos_batch(tmp_path, args, cache=cache_type())["errors"][0]["reason"] == "source_hash_mismatch"
    sample["source_sha256"] = hashlib.sha256(compressed.read_bytes()).hexdigest()
    assert dos_batch(tmp_path, args, cache=cache_type())["status"] == "blocked"
    compressed.write_bytes(original)
    sample["source_sha256"] = hashlib.sha256(original).hexdigest()
    assert dos_batch(tmp_path, args, cache=cache_type()) == remapped


def test_partial_collinear_projection_and_soc_through_mcp(tmp_path):
    from xml.etree import ElementTree as ET

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
    from scipy.integrate import quad

    args = joined_inputs(tmp_path)
    args["dataset"].pop("study")
    args["dataset"].update(
        components=["occupied"],
        dos_windows=[{"reference": "fermi", "window_ev": [-0.63, 0.42]}],
        spectra={"limit": 100},
    )
    args["dos_batch"].update(window_ev=[-0.63, 0.42], near_fermi_ev=0.25)
    samples = args["dos_batch"]["samples"]
    absolute_x = [-0.4, 0.37, 0.88, 1.6]
    y = [1.1, 3.2, 1.4, 2.3]
    for sample in samples[:2]:
        path = tmp_path / sample["path"]
        root = ET.parse(path).getroot()
        params = root.find(".//parameters")
        params.find("i[@name='ISPIN']").text = "2"
        if sample["id"] == "2":
            params.find("i[@name='LSORBIT']").text = "T"
        root.find(".//dos/i[@name='efermi']").text = "0.6"
        total = root.find(".//dos/total/array/set")
        partial = root.findall(".//dos/partial/array/set/set")
        for site in partial:
            site[0].clear()
            site[0].set("comment", "spin 1")
            for energy, density in zip(absolute_x, y, strict=True):
                ET.SubElement(site[0], "r").text = f"{energy} {density}"
        del total[:]
        for spin in (1, 2):
            table = ET.SubElement(total, "set", {"comment": f"spin {spin}"})
            for energy, density in zip(absolute_x, y, strict=True):
                ET.SubElement(table, "r").text = f"{energy} {density} 0"
        path.write_bytes(ET.tostring(root))
        sample["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

    server = start_mcp_server("compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)})
    try:
        initialize_mcp(server)
        assert "electronic-post" in call_mcp_tool(server, "chem_compute_list_servers", {"compact": True}, 2)["servers"]
        schemas = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "detail": "full",
        }, 3)
        assert schemas["tools"][0]["inputSchema"]["properties"]["dataset"]
        call = call_mcp_tool(server, "chem_compute_call_tool", {
            "server": "electronic-post", "tool": "sumo_band_dos_render", "arguments": args,
        }, 4)
        assert call["handler_executed"], call.get("error")
        report = call["result"]
    finally:
        server.kill()
        server.wait()
    x = np.asarray(absolute_x) - 0.6
    a, b, c = [
        quad(lambda t, k=k: t**k * np.interp(t, x, y), -0.63, 0.42, points=x)[0]
        for k in range(3)
    ]
    rows = {r["spin"]: r for r in report["rows"] if r["id"] == "1" and r["site"] == "metal"}
    assert tuple(rows["up"][name] for name in ("states", "center_ev", "width_ev")) == pytest.approx(
        (a, b / a, (c / a - (b / a) ** 2) ** 0.5)
    )
    assert rows["up"]["near_fermi_states"] == pytest.approx(
        quad(lambda t: np.interp(t, x, y), -0.25, 0.25, points=x)[0]
    )
    assert rows["down"]["projection_error"] == "orbital_or_spin_missing"
    assert rows["sum"]["projection_error"] == "incomplete_spin_projection"
    assert report["errors"][0]["reason"] == "noncollinear_not_supported"
    matrix = report["feature_matrix"]
    col = matrix["columns"].index(dict(site="metal", orbital="s", spin="down", metric="states", unit="states"))
    assert matrix["values"][0][col] is None
    assert matrix["missing_reasons"][0][col] == "orbital_or_spin_missing"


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
