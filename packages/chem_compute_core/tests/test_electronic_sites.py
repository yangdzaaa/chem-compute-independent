import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.parametrize("kind", ["cohp", "coop"])
def test_integrals(tmp_path, kind):
    d = load_mcp_module("servers.electronic_dataset")
    (tmp_path / "lobsterout").write_text(
        "finished successfully\nTotal spilling: 1 %\nTotal spilling: 2 %\n"
    )
    (tmp_path / (kind.upper() + "CAR.lobster")).write_text(
        "title\n2 2 3 -1 1 4\naverage\nNo.1:Fe1->O2(2.0)\n-1 0 0 -2 0 0 0 2 0\n0 0 0 0 -1 0 0 2 2\n1 0 0 2 0 0 0 2 4\n"
    )
    (tmp_path / ("I" + kind.upper() + "LIST.lobster")).write_text(
        "label atom1 atom2 distance translation value\n1 Fe1 O2 2.0 0 0 0 -1\nlabel atom1 atom2 distance translation value\n1 Fe1 O2 2.0 0 0 0 2\n"
    )
    src = dict(
        symbols=["Fe", "O"],
        fractional=[[0, 0, 0], [0, 0, 0.5]],
        lattice_angstrom=[[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        method={"ISPIN": 2},
        fermi_ev=4,
    )
    spec = dict(
        bond_label="1", bond_window_ev=[-1, 1], max_spilling_percent=3, integral_tolerance=0.01
    )
    values, info = d.bond(tmp_path, src, spec, {"metal": [1]}, kind)
    assert info["integrals"]["up"]["bonding"] == 1
    assert info["integrals"]["down"]["raw"] == 4
    assert info["integrals"]["down"]["bonding"] == (4 if kind == "coop" else 0)
    assert values[kind + "_window.up"] == 0
    spec["max_spilling_percent"] = 1
    with pytest.raises(ValueError, match="projection_insufficient"):
        d.bond(tmp_path, src, spec, {"metal": [1]}, kind)


def test_incremental(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from test_electronic_adsorption import inputs

    args = inputs(tmp_path)
    args["dataset"].pop("study")
    args["dataset"].update(workers=3, incremental=True)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    before = render(args)
    reads = []
    original = Path.open

    def spy(path, *a, **kwargs):
        if tmp_path in path.parents:
            reads.append(path.name)
        return original(path, *a, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    assert before["dataset"] == render(args)["dataset"]
    assert not reads
    path = tmp_path / "1.xml"
    stat = path.stat()
    path.write_bytes(path.read_bytes().replace(b">450<", b">451<"))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    reads.clear()
    after = render(args)
    assert reads == ["1.xml"]
    assert after["errors"][0]["reason"] == "source_hash_mismatch"
    assert after["dataset"]["rows"][1:] == before["dataset"]["rows"][1:]


def test_alignment():
    d = load_mcp_module("servers.electronic_dataset")
    bands = dict(
        fermi_ev=-1,
        channels={"up": dict(energy_ev=[[-2, 3]], projection=[[0.2, 0.1]])},
        projection={"atom": 1},
        kpoints_fractional=[[0, 0, 0]],
    )
    platforms = {
        side: dict(surface_checked=True, vacuum_ev=vac, fermi_ev=-1)
        for side, vac in zip(["lower", "upper"], [3, 4], strict=True)
    }
    aligned = d.aligned_bands(bands, platforms)
    assert aligned["relative_to_vacuum_ev"] == {
        "lower": {"up": [[-6, -1]]},
        "upper": {"up": [[-7, -2]]},
    }
    bands["fermi_ev"] = 1
    with pytest.raises(ValueError, match="fermi_mismatch"):
        d.aligned_bands(bands, platforms)


def test_surface(tmp_path):
    d = load_mcp_module("servers.electronic_dataset")
    src = dict(
        lattice_angstrom=[[4, 0, 0], [0, 4, 0], [1, 0, 10]],
        symbols=["Fe"],
        fractional=[[0, 0, 0.75]],
        fermi_ev=4,
    )
    header = "test\n1\n4 0 0\n0 4 0\n1 0 10\nFe\n1\nDirect\n0 0 .75\n\n1 1 8\n"
    path = tmp_path / "LOCPOT"
    path.write_text(header + "9 9 8 8 3 3 3 3\n")
    config = dict(
        windows=dict(lower=[0, 0.25], upper=[0.75, 1]),
        max_range_ev=0.01,
        surface=dict(origin_c=0.25, axis_sign=1, clearance_angstrom=1),
    )
    values, meta = d.slab(path, src, config)
    assert values["work_function.lower"] == 4
    assert meta["upper"]["normal"] == [0, 0, 1]
    config["surface"]["origin_c"] = 0
    with pytest.raises(ValueError, match="surface"):
        d.slab(path, src, config)
    path.write_text(header + "1 1 1 1 1 1 1 1\n")
    values, details = d.site_grid(path, src, {"a": [1]}, "chgdiff", 0.01)
    assert details["integral_e"] == 1 and values["a.chgdiff"] is None
