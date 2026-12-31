"""Line-mode public MCP arguments, native readback and legacy repair."""

from itertools import count

import pytest
from _mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    skill_example,
    start_mcp_server,
    write_minimal_vasp_input_set,
)
from pymatgen.io.vasp.inputs import Kpoints


def test_band_pairs_from_skill_roundtrip_through_compute(tmp_path):
    sample = skill_example("chem-vasp-real-compute-runbook", "vasp_kpoints_plan", case="band_pairs")
    args = sample["arguments"]
    rows = args["line_path"]
    wd = tmp_path / "parent"
    write_minimal_vasp_input_set(wd)
    check = dict(workdir=str(wd), periodic_boundary_flags=args["periodic_boundary_flags"])
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as proc:
        initialize_mcp(proc)
        ids = count(3)

        def call(tool, arguments, server="vasp"):
            reply = call_mcp_tool(
                proc,
                "chem_compute_call_tool",
                dict(server=server, tool=tool, arguments=arguments),
                next(ids),
            )
            assert reply.get("result"), reply.get("error")
            return reply["result"]

        plan = call("vasp_kpoints_plan", args)
        assert plan["status"] == "ok", plan
        bundle = dict(
            args,
            workdir=str(tmp_path / "bands"),
            poscar_path=str(wd / "POSCAR"),
            task_family="band",
            defer_potcar=True,
            write=False,
        )
        bundle["kpoints_strategy"] = bundle.pop("strategy")
        preview = call("vasp_input_bundle_compile", bundle)
        assert preview["status"] == "preview", preview
        assert preview["files"]["KPOINTS"]["content"] == plan["content"]
        builtin = dict(workdir=str(wd), mode="line", line_path=rows, write=True)
        rendered = call("vaspkit_generate_kpoints", builtin, "vaspkit-vtst")
        path = wd / "KPOINTS"
        assert rendered["written"] and path.read_text() == plan["content"]
        actual = Kpoints.from_file(path)
        assert actual.style.name == "Line_mode" and actual.num_kpts == 20
        assert actual.kpts == [(0, 0, 0), (0, 0.5, 0), (0, 0.5, 0), (0, 0.5, 0.5)]
        assert actual.labels == ["G", "Y", "Y", "M"]
        report = call("vasp_validate_input_set", check)
        assert report["status"] == "ok", report
        assert report["input_settings"]["kpoints"]["line_path"] == rows
        for bad in (
            {"line_path": rows[:3]},
            {"line_path": rows[1:3]},
            {"points_per_segment": 1},
            {"periodic_boundary_flags": [True, False, True]},
        ):
            assert call("vasp_kpoints_plan", args | bad)["content"] is None
        assert (
            call("vasp_input_bundle_compile", dict(bundle, task_family="dos"))["status"] == "BLOCK"
        )
        assert (
            call("vasp_input_bundle_compile", dict(bundle, kpoints_strategy="gamma"))["status"]
            == "BLOCK"
        )
        bad = call("vaspkit_generate_kpoints", dict(builtin, line_path=rows[:3]), "vaspkit-vtst")
        assert not bad["written"] and path.read_text() == plan["content"]
        path.write_text("old\n20\nLine-mode\nReciprocal\n" + "\n".join(rows) + "\n")
        report = call("vasp_validate_input_set", check)
        assert "line_path_label_first_requires_regeneration" in report["problems"]
        assert report["input_settings"]["kpoints"]["line_path"] == rows
        audit = call(
            "vasp_task_readiness_audit",
            dict(workdir=str(wd), task_family="band", stage="preflight"),
        )
        assert "kpoints.unparseable" in {item["check_id"] for item in audit["findings"]}


@pytest.mark.parametrize("axis", range(3))
def test_native_wire_pairs_must_stay_on_the_declared_axis(axis):
    from chem_compute_vasp.band_path import read_line_path

    flags = [i == axis for i in range(3)]
    row = " ".join("0.5" if f else "0" for f in flags)
    text = f"wire\n10\nLine-mode\nreciprocal\n0 0 0\n{row} ! edge\n"
    assert read_line_path(text, flags)[1] == []
    assert read_line_path(text, [not f for f in flags])[1]
    assert read_line_path(text, [False] * 3)[1]
