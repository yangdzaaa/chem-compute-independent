import hashlib

from _mcp_router_helpers import load_mcp_module


def test_partition(tmp_path, monkeypatch):
    from chem_compute_ml.dataset_ops import _read_csv_rows

    from chem_compute_vasp import electronic_descriptors as desc

    def fake(root, s, options):
        key = s["id"]
        src = dict(
            **s,
            method={"ENCUT": 450 if key in "ab" else 500},
            potential_titles={"O": "PAW_PBE O"},
            method_issues=[],
            symbols=["O"],
            spin_channels=["unpolarized"],
            electronic_converged=True,
            ionic_converged=True,
            fermi_ev=1,
        )
        return src, [
            dict(
                id=key,
                site="a",
                orbital="s",
                spin="unpolarized",
                atoms=[1],
                species=["O"],
                states=2,
                center_ev=0,
                width_ev=1,
                near_fermi_states=1,
                missing=[],
            ),
            dict(id=key, site="b", orbital="p", spin=None, missing=["site_map_missing"]),
        ]

    monkeypatch.setattr(desc, "sample_rows", fake)
    samples = [
        dict(id=k, path=k + ".xml", task_id=k, source_sha256=hashlib.sha256(k.encode()).hexdigest())
        for k in "abcd"
    ]
    module = load_mcp_module("servers.electronic_post")

    def run():
        return module.sumo_band_dos_render(
            dict(
                workdir=str(tmp_path),
                parse_only=True,
                dos_batch=dict(
                    samples=samples,
                    window_ev=[-1, 1],
                    near_fermi_ev=0.2,
                    selections=[
                        dict(site="a", orbital="s"),
                        dict(site="b", orbital="p", mapped=True),
                    ],
                    feature_matrix=True,
                    comparable_subsets=True,
                ),
            )
        )

    data = run()
    assert data["feature_matrix"]["ml_export"]["csv"] is None
    groups = data["comparable_subsets"]
    assert len(groups) == 2
    for group, keys in zip(groups, ["ab", "cd"], strict=True):
        matrix = group["feature_matrix"]
        assert matrix.keys() == data["feature_matrix"].keys()
        assert group["excluded"][0]["missing"] == ["site_map_missing"]
        rows, _ = _read_csv_rows(matrix["ml_export"]["csv"].encode())
        assert [r["sample_id"] for r in rows] == list(keys)
        assert matrix["provenance"][0]["resolved_sites"][0]["atoms"] == [1]
    samples[0]["task_id"] = "c"
    assert all(g["feature_matrix"]["ml_export"]["csv"] is None for g in run()["comparable_subsets"])


def test_spin_evidence(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from chem_compute_vasp import electronic_bands as bands

    p = dict(ISPIN=2, NBANDS=2)
    insulator = np.array([[[-1, 1], [1, 0]], [[-1, 1], [2, 0]]])
    run = SimpleNamespace(
        parameters=p,
        efermi=0,
        vasp_version="6",
        converged_ionic=True,
        converged_electronic=True,
        actual_kpoints=[[0, 0, 0], [0.5, 0, 0]],
        actual_kpoints_weights=[0.5, 0.5],
        eigenvalues={1: insulator, -1: np.array([[[-1, 1], [2, 0]], [[1, 0], [3, 0]]])},
    )
    monkeypatch.setattr(bands, "read_band_run", lambda path, **options: run)
    assert bands.bands(tmp_path, {})["spin_character"] == "sampled_half_metal"
    del run.eigenvalues[-1]
    assert bands.bands(tmp_path, {})["edges"]["type"] == "unknown"
    for flag in ("LSORBIT", "LNONCOLLINEAR"):
        p[flag] = True
        assert list(bands.bands(tmp_path, {})["channels"]) == ["spinor"]
        p[flag] = False


def test_stream_selection_and_truncation():
    import io
    from xml.etree import ElementTree as ET

    import pytest
    from chem_compute_vasp.electronic_bands import BandStream, DosStream

    xml = b"""<modeling><partial/><projected><array><field>s</field><field>p</field>
    <set><set comment="spin1"><set comment="kpoint 1"><set comment="band 1">
    <r>1 2</r><r>3 4</r></set></set></set></set></array></projected></modeling>"""
    stream = BandStream(io.BytesIO(xml), dict(atom=2, orbital="p"))
    assert b"".join(iter(lambda: stream.read(3), b"")) == b"<modeling></modeling>"
    assert stream.selected == {(1, 1, 1): 4}
    broken = BandStream(io.BytesIO(xml[:-2]), None)
    with pytest.raises(ET.ParseError):
        list(iter(lambda: broken.read(7), b""))

    atoms = b"""<modeling><atominfo><array name="atoms"><set>
    <rc><c>Fe</c><c>1</c></rc><rc><c>O</c><c>2</c></rc><rc><c>Ni</c><c>3</c></rc>
    </set></array></atominfo><dos><partial><array><set>
    <set><set><r>0 10</r></set></set>
    <set><set><r>0 20</r></set></set>
    <set><set><r>0 30</r></set></set>
    </set></array></partial></dos></modeling>"""
    selected = DosStream(io.BytesIO(atoms), {3}, {"Fe"})
    root = ET.fromstring(b"".join(iter(lambda: selected.read(5), b"")))
    rows = root.findall(".//partial/array/set/set")
    assert [row.findtext("set/r") for row in rows] == ["0 10", None, "0 30"]
