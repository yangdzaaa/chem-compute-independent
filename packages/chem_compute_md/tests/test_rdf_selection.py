"""Match verified trajectory sites without transmitting long index lists."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.interface import analyze_segments
from packages.chem_compute_md.tests.test_bulk_rdf import TOOL, _fixture
from packages.chem_compute_md.tests.test_native_rdf import ARGS, CLOCK, _frames


def test_element_resolution_on_labeled_native_frames(tmp_path):
    io = pytest.importorskip("ase.io")
    path = str(tmp_path / "XDATCAR")
    io.write(path, _frames(), format="vasp-xdatcar")

    def read(sites):
        return analyze_segments(
            paths=[path], topology=path, aimd=CLOCK, **(ARGS | dict(rdf_sites=sites))
        )["rdf"]

    expected = read(ARGS["rdf_sites"])
    sites = dict(reference=dict(element="Na"), neighbors=dict(element="O", expected_count=3))
    assert read(sites) == expected
    assert sites["reference"] == dict(element="Na")
    for bad in [dict(atom_name="O"), dict(element="o"), dict(element="O", expected_count=2)]:
        with pytest.raises(ValueError, match="RDF"):
            read(sites | dict(neighbors=bad))


def test_named_water_sites_and_resume(tmp_path):
    args = _fixture(tmp_path)
    same = dict(atom_name="O", residue_name="HOH", element="O", expected_count=3)
    sites = dict(reference=same, neighbors=same)
    first = analyze_segments(**(args | dict(paths=args["paths"][:1], rdf_sites=sites)))
    second = analyze_segments(**(args | dict(resume_state=first["resume_state"], rdf_sites=sites)))
    assert second["recovery"]["reused_selected_frames"] == 3
    expected = analyze_segments(
        **(args | dict(rdf_sites=dict(reference=[1, 2, 3], neighbors=[1, 2, 3])))
    )
    assert second["rdf"] == expected["rdf"]
    with pytest.raises(ValueError, match="matched 0"):
        analyze_segments(
            **(args | dict(rdf_sites=sites | dict(reference=same | dict(residue_name="NO"))))
        )


def test_router_compact_labels_full_profile(tmp_path, monkeypatch):
    md = pytest.importorskip("mdtraj")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    n = 200
    # Extra oxygen with the same atom name outside the selected residue.
    top = md.Topology()
    chain = top.add_chain()
    top.add_atom("NA", md.element.sodium, top.add_residue("NA", chain))
    top.add_atom("O", md.element.oxygen, top.add_residue("LIG", chain))
    for _ in range(n):
        top.add_atom("O", md.element.oxygen, top.add_residue("HOH", chain))
    xyz = np.zeros((2, n + 2, 3))
    xyz[:, 2:, 0] = np.arange(n) * 0.01
    trj = md.Trajectory(xyz, top, time=np.array([0.0, 1.0]))
    trj.unitcell_vectors = np.tile(np.eye(3) * 5, (2, 1, 1))
    gro = tmp_path / "solvent.gro"
    trr = tmp_path / "solvent.trr"
    trj[0].save(str(gro))
    trj.save(str(trr))
    sites = dict(reference=[0], neighbors=dict(atom_name="O", residue_name="HOH", expected_count=n))

    def call(**options):
        reply = chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool=TOOL,
                arguments=dict(
                    detail="rdf",
                    topology=str(gro),
                    paths=[str(trr)],
                    discard_ps=0,
                    stride=1,
                    rdf_edges_nm=[0.0, 0.505, 2.0],
                    rdf_sites=sites,
                    **options,
                ),
            )
        )
        assert reply["status"] == "ok", str(reply)[:740]
        return reply["result"]

    compact = call(
        project_root=str(tmp_path),
        execute=True,
        profile_report=dict(destination="review", label="Water"),
    )
    radial = compact["rdf"]
    assert radial["reference"] == [0]
    assert "neighbors" not in radial
    assert radial["coordination"] == [51.0, 200.0]
    info = radial["resolved_groups"]["neighbors"]
    ids = list(range(2, n + 2))
    assert info["matched_count"] == n and info["first_indices"] == ids[:8]
    assert (
        info["zero_based_indices_sha256"]
        == hashlib.sha256(np.asarray(ids, dtype="<i8")).hexdigest()
    )
    archive = json.loads((tmp_path / "review" / "profile-0.json").read_text())
    assert archive["selection"]["rdf_sites"] == sites
    assert archive["replicas"][0]["rdf"]["neighbors"] == ids
    full = call(response_detail="full", resume_state=compact["resume_state"])
    assert full["new_frames"] == 0 and full["rdf"]["neighbors"] == ids


def test_explicit_elements_distinguish_identical_gro_labels(tmp_path):
    args = _fixture(tmp_path)
    top = Path(args["topology"])
    text = top.read_text().replace("    2HOH      O", "    2LIG     NA")
    top.write_text(text.replace("    3HOH      O", "    3LIG    QQZ"))
    explicit = ["Na", "N", "C", "O"]
    raw = analyze_segments(**(args | dict(rdf_sites=dict(reference=[0, 1, 2], neighbors=[3]))))
    assert raw["rdf"]["element_source"] == "parsed_unverified"
    for i, symbol in enumerate(explicit[:3]):
        sites = dict(reference=dict(element=symbol, expected_count=1), neighbors=[3])
        result = analyze_segments(**(args | dict(topology_symbols=explicit, rdf_sites=sites)))
        assert result["rdf"]["reference"] == [i]
        assert result["rdf"]["site_summary"]["reference"][0]["element"] == symbol
        assert result["rdf"]["element_source"] == "caller_declared"
    with pytest.raises(ValueError, match="cover every atom"):
        analyze_segments(**args, topology_symbols=explicit[:3])
