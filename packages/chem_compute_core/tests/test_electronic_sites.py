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


def joined_inputs(root):
    import hashlib

    from test_electronic_adsorption import inputs

    args = inputs(root)
    config = args["dataset"]
    config.update(
        workers=3,
        incremental=True,
        components=["bader", "locpot", "chgdiff", "cohp", "coop", "occupied", "bands"],
        surface=dict(origin_c=0.75, axis_sign=1, clearance_angstrom=0.1),
        windows=dict(lower=[0, 0.2], upper=[0.8, 1]),
        max_range_ev=0.02,
        neutrality_tolerance_e=0.01,
        max_spilling_percent=3,
        bond_window_ev=[-1, 0],
        integral_tolerance=0.01,
    )
    args["dos_batch"]["selections"].append(dict(site="metal", orbital="s", atoms=[1]))
    for item in args["dos_batch"]["samples"]:
        key = item["id"]
        folder = root / key
        folder.mkdir()
        spec = config["files"][key]
        spec.update(
            directory=key,
            bond_label="1",
            valence_e=[8, 1],
            band_projection=dict(atom=1, orbital="s"),
        )
        metal = spec["energy"]["material_id"]
        path = root / item["path"]
        partial = '<set><set comment="spin 1"><r>-1 1</r><r>0 1</r><r>1 1</r></set></set>'
        eigen = "<set><r>-1 1</r><r>2 0</r></set>"
        weights = '<set comment="band 1"><r>0.9</r><r>0.1</r></set><set comment="band 2"><r>0.3</r><r>0.7</r></set>'
        bands = f'<eigenvalues><array><set><set comment="spin 1">{eigen * 2}</set></set></array></eigenvalues><projected><array><field>s</field><set><set comment="spin1"><set comment="kpoint 1">{weights}</set><set comment="kpoint 2">{weights}</set></set></set></array></projected>'
        path.write_text(
            path.read_text()
            .replace(
                "</dos>",
                f"<partial><array><field>energy</field><field>s</field><set>{partial * 2}</set></array></partial></dos>"
                + bands,
            )
            .replace("</parameters>", '<i type="int" name="NBANDS">2</i></parameters>')
            .replace(
                'name="kpointlist"><v>0 0 0</v>', 'name="kpointlist"><v>0 0 0</v><v>.5 0 0</v>'
            )
            .replace('name="weights"><v>1</v>', 'name="weights"><v>.5</v><v>.5</v>')
        )
        item["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        pos = (root / (key + ".pos")).read_text()
        (folder / "LOCPOT").write_text(pos + "\n1 1 12\n3 3 3 3 3 3 3 5 5 4 4 4\n")
        (folder / "CHGDIFF").write_text(pos + "\n1 1 2\n-1 1\n")
        (folder / "ACF.dat").write_text("1 0 0 0 7.5 0 0\n2 2 2 2 1.5 0 0\n")
        (folder / "lobsterout").write_text("finished successfully\nTotal spilling: 1 %\n")
        for kind in ("COHP", "COOP"):
            (folder / (kind + "CAR.lobster")).write_text(
                f"title\n2 1 2 -1 0 0\naverage\nNo.1:{metal}1->H2(3.4641)\n-1 0 0 -2 0\n0 0 0 -2 -2\n"
            )
            (folder / ("I" + kind + "LIST.lobster")).write_text(
                f"label atom1 atom2 distance translation value\n1 {metal}1 H2 3.4641 0 0 0 -2\n"
            )
    return args


def test_bader_does_not_reuse_legacy_charge_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "evidence"))
    args = joined_inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    cache = load_mcp_module("servers.electronic_cache").ElectronicCache
    get = cache.get
    seen = []

    def track(self, key, compute, **kwargs):
        if isinstance(key, list) and key[1:2] == ["bader"]:
            seen.append(key[0])
            # An old reader accepted incomplete charge rows. Seed only its namespace.
            get(self, ["companion.v17", *key[1:]], lambda: "[{}, {}]")
        return get(self, key, compute, **kwargs)

    monkeypatch.setattr(cache, "get", track)
    assert render(args)["dataset"]["rows"][0]["metal.bader_net"] == 0.5
    assert seen


def test_joined_inputs(tmp_path):
    args = joined_inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    data = render(args)
    assert data["dataset"]["csv"], data["dataset_summary"]
    assert data["dataset"]["rows"][0]["metal.bader_net"] == 0.5
    assert data["dataset"]["sources"]["1"]["aligned_bands"]["relative_to_vacuum_ev"]["upper"][
        "unpolarized"
    ][0] == [-6, -3]
    assert data["dataset"] == render(args)["dataset"]
    (tmp_path / "2" / "ACF.dat").unlink()
    partial = render(args)
    assert partial["dataset"]["rows"][1]["metal.bader_net"] is None
    assert partial["dataset"]["rows"][2] == data["dataset"]["rows"][2]


def test_damage_isolation(tmp_path):
    import hashlib

    args = joined_inputs(tmp_path)
    for idx in range(28):
        path = tmp_path / f"broken{idx}.xml"
        blob = f"<modeling><calculation>{idx}".encode()
        if idx % 2:
            path.write_bytes(blob)
        args["dos_batch"]["samples"].append(
            dict(
                id=path.stem,
                task_id=path.stem,
                path=path.name,
                source_sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
    result = load_mcp_module("servers.electronic_post").sumo_band_dos_render(args)
    assert len(result["errors"]) == 28
    assert result["dataset"]["csv"] is None
    assert all(r["metal.bader_net"] == 0.5 for r in result["dataset"]["rows"][:4])
    assert all(r["metal.bader_net"] is None for r in result["dataset"]["rows"][4:])


def test_integral_crosscheck():
    import numpy as np
    from scipy.integrate import quad

    d = load_mcp_module("servers.electronic_dataset")
    x = [-3, -1, 0.1, 2]
    y = [-2, 4, -3, 1]
    actual = d.integrate_bond(
        x, dict(raw=y, integrated_raw=[0] * 4, list_value_raw=0), [-2, 0.9], "cohp"
    )
    expected = quad(lambda t: max(-np.interp(t, x, y), 0), -2, 0.9, points=[-1, 0.1])[0]
    assert actual["bonding"] == pytest.approx(expected, abs=1e-7)
    assert actual["raw"] == pytest.approx(-actual["bonding"] - actual["antibonding"])
    raw = np.asarray(y)
    cumulative = np.r_[0, np.cumsum(np.diff(x) * (raw[1:] + raw[:-1]) / 2)]
    verified = d.integrate_bond(
        x, dict(raw=y, integrated_raw=cumulative, list_value_raw=0), [-2, 0.9], "cohp",
    )
    expected = quad(lambda t: np.interp(t, x, y), -2, 0.9, points=[-1, 0.1])[0]
    assert verified["cumulative_delta"] == pytest.approx(expected)
    assert verified["residual"] == pytest.approx(0, abs=1e-13)


def test_alignment():
    d = load_mcp_module("servers.electronic_dataset")
    bands = dict(
        fermi_ev=-1,
        channels={"up": dict(energy_ev=[[-2, 3]], projection=[[0.2, 0.1]])},
        projection={"atom": 1},
        kpoints_fractional=[[0, 0, 0]],
    )
    platforms = {
        side: dict(surface_checked=True, plateau_flat=True, vacuum_ev=vac, fermi_ev=-1)
        for side, vac in zip(["lower", "upper"], [3, 4], strict=True)
    }
    aligned = d.aligned_bands(bands, platforms)
    assert aligned["relative_to_vacuum_ev"] == {
        "lower": {"up": [[-6, -1]]},
        "upper": {"up": [[-7, -2]]},
    }
    platforms["lower"]["plateau_flat"] = False
    assert d.aligned_bands(bands, platforms)["relative_to_vacuum_ev"] == {"upper": {"up": [[-7, -2]]}}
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
    values, meta = d.slab(path, src, config)
    assert values["work_function.upper"] is None
    assert meta["upper"]["reason"] == "surface_windows_overlap_or_too_close"
    assert values["work_function.lower"] == 5
    src["output_parameters"] = dict(LDIPOL=True, IDIPOL=1, DIPOL=[0.0, 0.0, 0.75])
    config["surface"]["origin_c"] = 0.25
    values, meta = d.slab(path, src, config)
    assert values["work_function.lower"] is None
    assert meta["lower"]["reason"] == "slab_dipole_axis_unverified"
    path.write_text(header + "1 1 1 1 1 1 1 1\n")
    values, details = d.site_grid(path, src, {"a": [1]}, "chgdiff", 0.01)
    assert details["integral_e"] == 1 and values["a.chgdiff"] is None
