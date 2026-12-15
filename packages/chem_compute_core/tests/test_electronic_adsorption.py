import hashlib

import pytest
from _mcp_router_helpers import load_mcp_module


def xml(symbols, energy, density):
    def field(k, v):
        kind = (
            "logical"
            if isinstance(v, bool)
            else "int"
            if isinstance(v, int)
            else "string"
            if isinstance(v, str)
            else "float"
        )
        return f'<i type="{kind}" name="{k}">{str(v)[0] if kind == "logical" else v}</i>'

    params = dict(
        ISPIN=1,
        LSORBIT=False,
        LNONCOLLINEAR=False,
        LORBIT=11,
        GGA="PE",
        LMETAGGA=False,
        LHFCALC=False,
        LDAU=False,
        LUSE_VDW=False,
        PREC="A",
        LASPH=False,
        NEDOS=3,
        ICHARG=2,
        EDIFF=1e-5,
        ISMEAR=0,
        SIGMA=0.05,
        ENMAX=450,
        IVDW=11,
        NSW=0,
        NELM=60,
        IBRION=-1,
        NELECT=sum(1 if s == "H" else 8 for s in symbols),
    )
    atoms = "".join(f"<rc><c>{s}</c></rc>" for s in symbols)
    types = "".join(
        f"<rc><c>1</c><c>{s}</c><c>1</c><c>1</c><c>PAW_PBE {s} 2005</c></rc>" for s in symbols
    )
    coords = "<v>0 0 0</v>" + "<v>.5 .5 .5</v>" * (len(symbols) - 1)
    structure = f'<crystal><varray name="basis"><v>4 0 0</v><v>0 4 0</v><v>0 0 4</v></varray></crystal><varray name="positions">{coords}</varray>'
    en = f'<energy><i name="e_0_energy">{energy}</i><i name="e_fr_energy">{energy}</i></energy>'
    return f"""<modeling><generator><i name="version" type="string">6.2.1</i></generator><incar/>
    <kpoints><generation param="Gamma"><v name="divisions">1 1 1</v><v name="usershift">0 0 0</v></generation><varray name="kpointlist"><v>0 0 0</v></varray><varray name="weights"><v>1</v></varray></kpoints>
    <parameters>{"".join(field(k, v) for k, v in params.items())}</parameters>
    <atominfo><array name="atoms"><set>{atoms}</set></array><array name="atomtypes"><set>{types}</set></array></atominfo>
    <structure name="initialpos">{structure}</structure>
    <calculation><scstep>{en}</scstep>{en}<structure>{structure}</structure>
    <dos><i name="efermi">0</i><total><array><set><set comment="spin 1"><r>-1 1 0</r><r>0 {density} 1</r><r>1 1 2</r></set></set></array></total></dos></calculation>
    <structure name="finalpos">{structure}</structure></modeling>"""


def inputs(root):
    def source(key, symbols, energy, density=1):
        path = root / (key + ".xml")
        path.write_text(xml(symbols, energy, density))
        return dict(
            id=key, path=path.name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )

    samples = []
    files = {}
    gas = source("H", ["H"], -2)
    for n, metal in enumerate(["Fe", "Co", "Ni", "Cu"], 1):
        key = str(n)
        pos = root / (key + ".pos")
        pos.write_text(f"test\n1\n4 0 0\n0 4 0\n0 0 4\n{metal} H\n1 1\nDirect\n0 0 0\n.5 .5 .5\n")
        samples.append(
            dict(
                **source(key, [metal, "H"], -12 - n, n),
                task_id="task" + key,
                evidence={"structure": {"path": pos.name}},
            )
        )
        files[key] = dict(
            directory=".",
            adsorption=dict(
                parent_id=metal, substrate_id=metal, site_label="cell", atoms=[2], species=["H"]
            ),
            energy=dict(
                clean=source(metal, [metal], -10),
                isolated=gas,
                material_id=metal,
                configuration_id="top" + key,
                rotation_group="rot" + key,
                coverage_ml=0.25,
            ),
        )
    return dict(
        workdir=str(root),
        parse_only=True,
        dos_batch=dict(
            samples=samples,
            selections=[dict(site="cell", orbital="total")],
            window_ev=[-1, 1],
            near_fermi_ev=0.25,
        ),
        dataset=dict(
            components=["occupied"],
            files=files,
            detail=True,
            study=dict(features=["dos.cell.total.unpolarized.states"]),
        ),
    )


def test_references(tmp_path):
    args = inputs(tmp_path)
    render = load_mcp_module("servers.electronic_post").sumo_band_dos_render
    data = render(args)
    assert data["dataset"]["csv"], (data.get("errors"), data["dataset_summary"])
    study = data["adsorption_study"]
    assert [r["delta_e_ev"] for r in study["observations"]] == [-1, -2, -3, -4]
    files = args["dataset"]["files"]
    files["1"]["energy"]["clean"] = files["2"]["energy"]["clean"]
    files["3"]["energy"]["isolated"] = {
        **files["3"]["energy"]["isolated"],
        "source_sha256": "0" * 64,
    }
    bad = render(args)["adsorption_study"]
    assert "clean_composition" in bad["observations"][0]["reason"]
    assert "source_hash_mismatch" in bad["observations"][2]["reason"]
    assert bad["observations"][1]["delta_e_ev"] == pytest.approx(-2)
