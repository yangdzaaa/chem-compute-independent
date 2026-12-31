"""Crossing a chosen zero and proving metallic occupation are different observations."""

import hashlib

from _mcp_router_helpers import load_chem_mcp_server
from jsonschema import validate
from test_electronic_adsorption import xml


def _source(
    folder,
    label,
    name,
    spin=2,
    smear=0,
    icharg=2,
    nupdown=None,
    fermi=0,
    zero_weight=False,
    nelect=2,
):
    flat = [[(-1, 1), (1, 0)], [(-1, 1), (1, 0)]]
    down = {
        "over": [[(-1, 1), (1, 0)], [(0.3, 1), (1, 0)]],
        "under": [[(-1, 1), (-0.3, 0)], [(-1, 1), (1, 0)]],
        "consistent": [[(-1, 1), (-0.7, 1)], [(0.3, 0), (1, 0)]],
        "smear": [[(-1, 1), (-0.03, 0.8)], [(0.03, 0.2), (1, 0)]],
    }[name]
    text = xml(["H", "H"], -1, 1)
    if spin == 2:
        text = text.replace(
            "</set></set></array></total>",
            '</set><set comment="spin 2"><r>-1 1 0</r><r>0 1 1</r><r>1 1 2</r></set></set></array></total>',
        )
    text = text.replace('name="NELECT">2', f'name="NELECT">{nelect}')
    text = text.replace('name="ISPIN">1', f'name="ISPIN">{spin}')
    text = text.replace('name="ISMEAR">0', f'name="ISMEAR">{smear}')
    text = text.replace('name="efermi">0', f'name="efermi">{fermi}')
    text = text.replace('name="ICHARG">2', f'name="ICHARG">{icharg}')
    text = text.replace('name="divisions">1 1 1', 'name="divisions">2 1 1')
    text = text.replace(
        'name="kpointlist"><v>0 0 0</v>', 'name="kpointlist"><v>0 0 0</v><v>0.5 0 0</v>'
    )
    weights = "<v>1</v><v>0</v>" if zero_weight else "<v>.5</v><v>.5</v>"
    text = text.replace('name="weights"><v>1</v>', 'name="weights">' + weights)
    control = "" if nupdown is None else f'<i type="float" name="NUPDOWN">{nupdown}</i>'
    text = text.replace(
        "</parameters>", '<i type="int" name="NBANDS">2</i>' + control + "</parameters>"
    )
    rows = "<eigenvalues><array><set>"
    for sid, data in enumerate(([flat, down] if spin == 2 else [down]), 1):
        rows += f'<set comment="spin {sid}">'
        for k, table in enumerate(data, 1):
            rows += (
                f'<set comment="kpoint {k}">'
                + "".join(f"<r>{e} {occ}</r>" for e, occ in table)
                + "</set>"
            )
        rows += "</set>"
    text = text.replace("</calculation>", rows + "</set></array></eigenvalues></calculation>")
    p = folder / (label + ".xml")
    p.write_text(text)
    return dict(id=label, path=p.name, source_sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def test_sampled_crossing_with_conflicting_xml_occupations(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path / "cache"))
    samples = [
        _source(tmp_path, "filled_above", "over"),
        _source(tmp_path, "empty_below", "under"),
        _source(tmp_path, "scalar", "over", spin=1),
        _source(tmp_path, "flipped", "consistent"),
        _source(tmp_path, "partial", "smear"),
        _source(tmp_path, "constrained", "over", nupdown=0),
        _source(tmp_path, "fixed", "over", smear=-2),
        _source(tmp_path, "zero_weight", "over", zero_weight=True),
        _source(tmp_path, "non_scf", "over", icharg=11),
        _source(tmp_path, "scalar_unknown", "over", spin=1, nelect=1),
        _source(tmp_path, "fermi_dirac", "over", smear=-1),
        dict(
            _source(tmp_path, "reference", "over", icharg=11, fermi=0.5),
            scf=_source(tmp_path, "parent", "consistent"),
        ),
    ]
    server = load_chem_mcp_server()
    request = {"server": "electronic-post", "tool": "sumo_band_dos_render"}
    [tool] = server.chem_compute_list_tools({**request, "detail": "input"})["tools"]

    def call(detail):
        args = dict(
            workdir=str(tmp_path),
            parse_only=True,
            analysis_batch=dict(samples=samples, persistent_cache=True, detail=detail),
        )
        validate(args, tool["inputSchema"])
        response = server.chem_compute_call_tool(
            {**request, "arguments": args, "execution_mode": "assist"}
        )
        assert response["call_status"] == "ok", response.get("error")
        result = response["result"]
        assert not result.get("errors"), result
        return result

    first = call(False)
    hot = call(True)
    assert hot["disk_hits"] == len(samples)
    for batch in first, hot:
        rows = {row["id"]: row for row in batch["records"]}
        for sample in "filled_above", "empty_below", "scalar", "fermi_dirac":
            row = rows[sample]
            assert row["edges"]["type"] == "unknown", row
            assert "spin_character" not in row
            assert "check_sampling_occupations_and_convergence" in row["recovery"]
            channel = row["channels"]["unpolarized" if sample == "scalar" else "down"]
            assert channel["edges"]["gap_ev"] is None
            assert channel["occupation_review"]["sampled_crossing"]
            assert channel["occupation_review"]["status"] == "conflict"
            if sample != "scalar":
                assert row["channels"]["up"]["edges"]["gap_ev"] == 2
        for sample in "flipped", "partial":
            assert rows[sample]["spin_character"] == "sampled_half_metal"
        assert rows["scalar_unknown"]["channels"]["unpolarized"]["occupation_review"]["reason"] == (
            "scalar_filling_normalization_unverified"
        )
        assert rows["reference"]["fermi_ev"] == 0
        assert rows["reference"]["edges"]["type"] == "metal"
        for sample in "constrained", "fixed", "zero_weight", "reference":
            assert rows[sample]["channels"]["down"]["occupation_review"]["status"] == "not_checked"
        assert rows["non_scf"]["edges"]["reason"] == "fixed_density_fermi_not_verified_against_scf"
    first_down = rows["filled_above"]["channels"]["down"]
    assert first_down["occupation_review"]["kpoint_1based"] == 2
    assert first_down["occupation_review"]["band_1based"] == 1
    assert first_down["occupation"][1][0] == 1
    assert first_down["energy_ev"][1][0] == 0.3
