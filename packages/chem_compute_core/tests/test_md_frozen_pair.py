"""Frozen MD fragments: explicit batch roles, re-read synthetic PySCF log fixtures."""

from hashlib import sha256

import pytest
from _mcp_router_helpers import load_mcp_module
from test_campaign_handoffs import plan


def test_md_frozen_pair(tmp_path):
    xyz = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [2.9, 0, 0], [3.9, 0, 0], [2.9, 1, 0]]

    def task(name, ids, energy, shift=0, basis="def2-svp"):
        frame = dict(
            time_ps=0.25,
            step=250,
            joined_frame=5,
            particle_ids=ids,
            symbols=["O", "H", "H"] * (len(ids) // 3),
            positions=[[xyz[i][0] + shift, *xyz[i][1:]] for i in ids],
            cell=[[20, 0, 0], [0, 20, 0], [0, 0, 20]],
        )
        h = dict(
            source="a" * 64 + ":seed=1:segment=0:frame=5:topology=" + "b" * 64,
            topology="box.gro",
            length_unit="angstrom",
            center=ids[0],
            neighbors=ids[3:] if len(ids) == 6 else ids[1:],
            cutoff_angstrom=3,
            target="dft",
            pbc=[False] * 3,
            exports=["pyscf"],
            frames=[frame],
            frame_time_ps=0.25,
            equilibrated_after_ps=0,
            charge=0,
            spin=0,
        )
        row = plan(h)["required_followups"][0]
        path = tmp_path / f"{name}.log"
        path.write_text(
            f"[INPUT] num. atoms = {len(ids)}\n[INPUT] charge = 0\n[INPUT] spin (= nelec alpha-beta = 2S) = 0\n"
            + "".join(
                f"[INPUT] {j} {s} {x} {y} {z} AA\n"
                for j, (s, (x, y, z)) in enumerate(row["fragments"]["pyscf"]["atom"], 1)
            )
            + f"basis = {basis}\nmethod = RKS\nXC functionals = pbe\nconverged SCF energy = {energy}\n"
        )
        h["output_files"] = dict(
            pyscf=dict(
                path=str(path),
                sha256=sha256(path.read_bytes()).hexdigest(),
                fragment_sha256=row["fragment_sha256"]["pyscf"],
                exit_code=0,
            )
        )
        return dict(task_id=name, task_family="md_interface", gate_status="PASS", handoff=h)

    plan_batch = load_mcp_module("mcp_campaign_tools").chem_compute_campaign_plan_followups
    ab = task("AB", list(range(6)), -152.01)
    a = task("A", [0, 1, 2], -76.0)
    b = task("B", [3, 4, 5], -76.0)

    def check(items, positive=False):
        request = dict(
            task_family="bridge_batch",
            items=items,
            md_frozen_pair=dict(dimer="AB", center="A", water="B"),
        )
        report = plan_batch(dict(task=request))["md_frozen_pair"]
        assert report["components"]["dimer"]["observation"]["source_value"] == -152.01
        if not positive:
            assert report["status"] == "unavailable" and report["reasons"]
            assert "interaction_ha" not in report and "interaction_kj_mol" not in report
        return report

    report = check([b, ab, a], True)
    assert report["interaction_ha"] == pytest.approx(-0.01)
    assert report["interaction_kj_mol"] == pytest.approx(-26.255, abs=0.001)
    check([ab, a])
    frame = b["handoff"]["frames"][0]

    def changed(**patch):
        return b | dict(handoff=b["handoff"] | patch)

    for bad in [dict(step=251), dict(joined_frame=7)]:
        check([ab, a, changed(frames=[frame | bad])])
    check([ab, a, changed(output_files=a["handoff"]["output_files"])])
    check([ab, a, changed(source="x")])
    check([ab, a, changed(frames=[frame | dict(particle_ids=[3, 4, 1])], neighbors=[4, 1])])
    check([ab, a, task("B", [3, 4, 5], -76.0, shift=1)])
    check([ab, a, task("B", [3, 4, 5], -76.0, basis="sto-3g")])
