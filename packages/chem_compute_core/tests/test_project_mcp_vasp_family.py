from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from _mcp_test_helpers import (
    ROOT,
    call_mcp_tool,
    import_vasp_server,
    initialize_mcp,
    mcp_request,
    skill_example,
    start_mcp_server,
    vasp_submit_input_bundle_refs,
    vasp_submit_structure_package_refs,
    write_adsorption_vasp_input_set,
    write_completed_vasp_task,
    write_minimal_vasp_input_set,
)


def vasp_monitor_frame(
    *,
    source: str,
    key: str = "",
    status: str = "observed",
    payload: str = "",
    failure_class: str = "",
) -> str:
    fields = [
        "__CHEM_MONITOR_FRAME__",
        "v1",
        source,
        key.encode("utf-8").hex(),
        status,
        b"2026-07-20T08:00:00Z".hex(),
        b"2026-07-20T08:00:01Z".hex(),
        failure_class.encode("utf-8").hex(),
        str(len(payload.encode("utf-8"))),
    ]
    return "|".join(fields) + "\n" + payload + "\n"


def vasp_parser_file_frame(
    *,
    source: str,
    requested_path: str,
    payload: str,
    resolved_path: str | None = None,
) -> str:
    resolved = resolved_path or requested_path
    key = "|".join(
        [
            "v1",
            requested_path.encode("utf-8").hex(),
            resolved.encode("utf-8").hex(),
            str(len(payload.encode("utf-8"))),
            "0",
        ]
    )
    return vasp_monitor_frame(
        source=source,
        key=key,
        payload=payload + "__CHEM_MONITOR_FILE_END__",
    )


def remote_neb_parser_fixture(
    workdir: str,
    *,
    resolved_overrides: dict[str, str] | None = None,
    include_progress: bool = True,
    progress_status: str = "observed",
    progress_resolved_path: str | None = None,
    duplicate_progress: bool = False,
    images_tag: str = "1",
    image_ids: tuple[str, ...] = ("00", "01", "02"),
) -> str:
    resolved_overrides = resolved_overrides or {}
    poscar = """single atom image
1.0
3.0 0.0 0.0
0.0 3.0 0.0
0.0 0.0 12.0
Fe
1
Direct
0.0 0.0 0.0
"""
    oszicar = "   4 F= -.80000000E+01 E0= -.79000000E+01  d E =-.10E-02\n"
    outcar = """ POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
 0.0 0.0 0.0 0.1 0.2 0.2
 total drift: 0.0 0.0 0.0
 free  energy   TOTEN  =        -8.000000 eV
 magnetization (x)
 # of ion       s       p       d       tot
 --------------------------------------------------
     1        0.010   0.020   2.100   2.130
 --------------------------------------------------
 tot          0.010   0.020   2.100   2.130
 reached required accuracy - stopping structural energy minimisation
"""
    workdir_hex = workdir.encode("utf-8").hex()
    progress_resolved_hex = (progress_resolved_path or workdir).encode("utf-8").hex()
    progress_frame = vasp_monitor_frame(
        source="progress",
        key=workdir,
        payload=(f"__CHEM_TASK_META__|{workdir_hex}|{progress_status}|{progress_resolved_hex}|\n"),
    )
    frames = [
        *([progress_frame] if include_progress else []),
        *([progress_frame] if include_progress and duplicate_progress else []),
        vasp_monitor_frame(source="images", key=workdir, payload="\n".join(image_ids)),
        vasp_parser_file_frame(
            source="parser_file",
            requested_path=f"{workdir}/INCAR",
            resolved_path=resolved_overrides.get(f"{workdir}/INCAR"),
            payload=(
                f"ENCUT = 400\nEDIFF = 1E-5\nIMAGES = {images_tag}\nIBRION = 3\n"
                "POTIM = 0.1\nLCLIMB = .TRUE.\nSPRING = -5\n"
            ),
        ),
        vasp_parser_file_frame(
            source="parser_file",
            requested_path=f"{workdir}/runbook.md",
            resolved_path=resolved_overrides.get(f"{workdir}/runbook.md"),
            payload="method profile: neb\n",
        ),
    ]
    for image_id in image_ids:
        image_path = f"{workdir}/{image_id}"
        for name, text in (
            ("POSCAR", poscar),
            ("CONTCAR", poscar),
            ("OSZICAR", oszicar),
            ("OUTCAR", outcar),
        ):
            frames.append(
                vasp_parser_file_frame(
                    source="image_file",
                    requested_path=f"{image_path}/{name}",
                    resolved_path=resolved_overrides.get(f"{image_path}/{name}"),
                    payload=text,
                )
            )
    return "".join(frames)


def vasp_result_qualification_refs(ref: str = "fixture") -> dict[str, object]:
    structure_summary = vasp_submit_structure_package_refs(ref)["structure_package_summary"]
    input_summary = vasp_submit_input_bundle_refs(ref)["input_bundle_summary"]
    return {
        "structure_package_ref": f"structure-package:{ref}",
        "input_bundle_ref": f"input-bundle:{ref}",
        "method_profile_ref": f"method-profile:{ref}",
        "reference_state_ref": f"reference-state:{ref}",
        "convergence_gate_ref": f"convergence-gate:{ref}",
        "convergence_gate_status": "PASS",
        "evidence_packet_ref": f"evidence-packet:{ref}",
        "structure_package_summary": structure_summary,
        "input_bundle_summary": input_summary,
    }


def write_neb_parser_fixture(
    workdir: Path,
    *,
    image_energies: tuple[tuple[str, float], ...],
    neb_dat: str,
    force_image_ids: set[str] | None = None,
) -> None:
    write_minimal_vasp_input_set(workdir)
    (workdir / "INCAR").write_text("IMAGES=1\n", encoding="utf-8")
    force_image_ids = force_image_ids or {image for image, _ in image_energies}
    poscar = (workdir / "POSCAR").read_text(encoding="utf-8")
    for image, energy in image_energies:
        image_dir = workdir / image
        image_dir.mkdir()
        (image_dir / "POSCAR").write_text(poscar, encoding="utf-8")
        (image_dir / "OSZICAR").write_text(
            f" 1 F= {energy:.6E} E0= {energy:.6E} d E =-.1E-04\n", encoding="utf-8"
        )
        outcar = (
            "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0.0 0.0 0.02\n---\n"
            if image in force_image_ids
            else "OUTCAR started without a complete force block\n"
        )
        (image_dir / "OUTCAR").write_text(outcar, encoding="utf-8")
    (workdir / "neb.dat").write_text(neb_dat, encoding="utf-8")


def vasp_structure_package_summary(ref: str = "fixture") -> dict[str, object]:
    return {
        "structure_package_ref": f"structure-package:{ref}",
        "source_artifact_ref": f"source-artifact:{ref}",
        "canonical_object_ref": f"canonical-structure:{ref}",
        "conversion_receipt_ref": f"conversion-receipt:{ref}",
        "lineage_ref": f"structure-lineage:{ref}",
        "task_family_structure_gate_ref": f"structure-gate:{ref}",
        "task_family_structure_gate_status": "PASS",
    }


def vasp_input_bundle_summary(ref: str = "fixture") -> dict[str, object]:
    return {
        "input_bundle_ref": f"input-bundle:{ref}",
        "input_bundle_manifest_ref": f"input-bundle-manifest:{ref}",
        "input_bundle_gate_ref": f"input-bundle-gate:{ref}",
        "input_bundle_gate_status": "PASS",
        "final_input_materialization_preflight_ref": f"vasp-final-input-preflight:{ref}",
        "materialization_authorization_preview_ref": (
            f"vasp-materialization-authorization-preview:{ref}"
        ),
    }


def test_vasp_local_parser_inputs_emit_transport_receipts(tmp_path: Path) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")

    outcar = tmp_path / "OUTCAR"
    outcar.write_text(
        "vasp.6.4.0\nreached required accuracy\n"
        "General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    vasprun = tmp_path / "vasprun.xml"
    vasprun.write_text(
        '<modeling><generator><i name="version">6.4.0</i></generator>'
        "<calculation></calculation></modeling>",
        encoding="utf-8",
    )
    oszicar = tmp_path / "OSZICAR"
    oszicar.write_text(" 1 F= -1.0 E0= -1.0 d E =-.1\n", encoding="utf-8")

    outcar_payload = vasp.vasp_parse_outcar_summary({"path": str(outcar)})
    vasprun_payload = vasp.vasp_parse_vasprun({"path": str(vasprun)})
    oszicar_payload = vasp.vasp_parse_oszicar({"path": str(oszicar)})

    for payload, path, logical_name in [
        (outcar_payload, outcar, "OUTCAR"),
        (vasprun_payload, vasprun, "vasprun.xml"),
        (oszicar_payload, oszicar, "OSZICAR"),
    ]:
        assert payload["status"] == "ok"
        assert payload["execution_location"] == "local_process"
        assert payload["transport"] == "local_filesystem"
        receipt = payload["transport_receipt"]
        assert receipt["operation"] == "parser_input"
        assert receipt["status"] == "completed"
        observation = receipt["observations"][0]
        assert observation["logical_name"] == logical_name
        assert observation["path_domain"] == "local_filesystem"
        assert observation["requested_path"] == str(path)
        assert observation["resolved_path"] == str(path.resolve())
        assert observation["exists"] is True


def test_vasp_local_parsers_refuse_remote_posix_paths_before_windows_localization(
    monkeypatch: Any,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")

    path_calls: list[str] = []
    read_calls: list[str] = []

    def forbidden_path(value: object) -> Path:
        path_calls.append(str(value))
        raise AssertionError("Path must not receive a remote POSIX parser input on Windows")

    def forbidden_read(*_args: object, **_kwargs: object) -> str:
        read_calls.append("called")
        raise AssertionError("remote POSIX parser input must not be read locally")

    parser_inputs = importlib.import_module("servers.vasp_parser_snapshots")
    convergence = importlib.import_module("servers.vasp_convergence")
    monkeypatch.setattr(parser_inputs, "WINDOWS_PATHS", True)
    monkeypatch.setattr(parser_inputs, "Path", forbidden_path)
    monkeypatch.setattr(convergence, "stream_outcar_summary", forbidden_read)
    monkeypatch.setattr(convergence, "stream_vasprun_summary", forbidden_read)
    remote_path = "/home/gengzi/yzw/vasp/projects/run/OUTCAR"

    for parser in (
        vasp.vasp_parse_outcar_summary,
        vasp.vasp_parse_vasprun,
        vasp.vasp_parse_oszicar,
    ):
        payload = parser({"path": remote_path})
        assert payload["status"] == "BLOCK"
        assert payload["failure_class"] == "remote_path_requires_snapshot"
        assert payload["blockers"] == ["remote_path_requires_snapshot"]
        assert payload["path"] == remote_path
        assert "D:\\home" not in payload["path"]
        observation = payload["transport_receipt"]["observations"][0]
        assert observation["path_domain"] == "remote_posix"
        assert observation["requested_path"] == remote_path
        assert observation["resolved_path"] is None
        assert observation["status"] == "failed"
    assert path_calls == []
    assert read_calls == []


def test_vasp_remote_parsers_snapshot_before_local_parse(
    tmp_path: Path, monkeypatch: Any
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    snapshot_workdir = tmp_path / "snapshot"
    snapshot_workdir.mkdir()
    (snapshot_workdir / "OUTCAR").write_text(
        "vasp.6.4.0\nreached required accuracy\n"
        "General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    (snapshot_workdir / "OSZICAR").write_text(
        " 1 F= -1.0 E0= -1.0 d E =-.1\n", encoding="utf-8"
    )
    (snapshot_workdir / "vasprun.xml").write_text(
        '<modeling><generator><i name="version">6.4.0</i></generator>'
        "<calculation></calculation></modeling>",
        encoding="utf-8",
    )

    def fake_snapshot(**kwargs: object) -> dict[str, object]:
        assert kwargs["source_workdir"] == "/home/gengzi/yzw/project/run"
        assert kwargs["target"] == "yzw-cluster"
        return {
            "status": "ok",
            "source_workdir": kwargs["source_workdir"],
            "local_workdir": str(snapshot_workdir),
            "files": [
                {
                    "name": name,
                    "exists": True,
                    "fetched": True,
                    "size": (snapshot_workdir / name).stat().st_size,
                }
                for name in ["OUTCAR", "OSZICAR", "vasprun.xml"]
            ],
            "execution": {"status": "completed"},
        }

    campaign_paths = importlib.import_module("servers.vasp_campaign_paths")
    monkeypatch.setattr(campaign_paths, "snapshot_remote_single_vasp_workdir", fake_snapshot)
    arguments = {
        "backend": "remote",
        "target": "yzw-cluster",
        "remote_max_file_bytes": 8_000_000,
    }
    outcar = vasp.vasp_parse_outcar_summary(
        {**arguments, "path": "/home/gengzi/yzw/project/run/OUTCAR"}
    )
    oszicar = vasp.vasp_parse_oszicar(
        {**arguments, "path": "/home/gengzi/yzw/project/run/OSZICAR"}
    )
    vasprun = vasp.vasp_parse_vasprun(
        {**arguments, "path": "/home/gengzi/yzw/project/run/vasprun.xml"}
    )

    for payload, logical_name in [
        (outcar, "OUTCAR"),
        (oszicar, "OSZICAR"),
        (vasprun, "vasprun.xml"),
    ]:
        assert payload["status"] == "ok"
        assert payload["backend"] == "remote"
        assert payload["target"] == "yzw-cluster"
        assert payload["path"] == f"/home/gengzi/yzw/project/run/{logical_name}"
        assert payload["execution_location"] == "local_snapshot"
        assert payload["transport"] == "snapshot_replay"
        observation = payload["transport_receipt"]["observations"][0]
        assert observation["logical_name"] == logical_name
        assert observation["path_domain"] == "remote_posix"
        assert observation["requested_path"] == payload["path"]
        assert observation["exists"] is True


def test_vasp_neb_remote_snapshot_parser_never_localizes_posix_workdir(
    monkeypatch: Any,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"
    path_calls: list[str] = []

    def forbidden_path(value: object) -> Path:
        path_calls.append(str(value))
        raise AssertionError("remote_workdir must not enter local Path")

    neb_observation = importlib.import_module("servers.vasp_neb_observation")
    values = importlib.import_module("servers.vasp_values")
    monkeypatch.setattr(values, "WINDOWS_PATHS", True)
    monkeypatch.setattr(neb_observation, "Path", forbidden_path)

    payload = vasp.vasp_parse_neb(
        {
            "backend": "remote",
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
        }
    )

    assert payload["contract_version"] == "chem_compute_vasp.neb_observation.v1"
    assert payload["requested_workdir"] == remote_workdir
    assert payload["path_domain"] == "remote_posix"
    assert payload["transport_receipt"]["execution_location"] == "fixture"
    internal = next(image for image in payload["images"] if image["image_id"] == "01")
    assert internal["ionic_step"] == 4
    assert internal["final_energy_ev"] == -8.0
    assert internal["max_force_ev_per_ang"] == pytest.approx(0.3)
    assert internal["required_accuracy"] == "reached"
    assert internal["local_moments"][0]["species"] == "Fe"
    outcar_path = f"{remote_workdir}/01/OUTCAR"
    outcar_observation = next(
        item
        for item in payload["transport_receipt"]["observations"]
        if item["requested_path"] == outcar_path
    )
    assert outcar_observation["resolved_path"] == outcar_path
    assert outcar_observation["byte_size"] > 0
    assert payload["can_promote_to_success"] is False
    assert path_calls == []


@pytest.mark.parametrize(
    "declared, ids, blocker, roles",
    [
        ("2", ("00", "01", "02"), "missing_neb_image:03", ["initial", "internal", "internal"]),
        ("2", ("01", "02", "03"), "missing_neb_image:00", ["internal", "internal", "final"]),
        ("1", ("00", "01", "02", "03"), "unexpected_neb_image:03", ["initial", "internal", "final"]),
        ("1; IMAGES = 2", ("00", "01", "02"), "neb_images_invalid", None),
        ("-1", ("00", "01", "02"), "neb_images_invalid", None),
    ],
)
def test_neb_snapshot_never_substitutes_a_present_directory_for_an_endpoint(
    declared, ids, blocker, roles, monkeypatch,
):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    root = "/work/neb"
    arguments = dict(
        remote_workdir=root, target="yzw-cluster",
        fixture_stdout=remote_neb_parser_fixture(root, images_tag=declared, image_ids=ids),
    )
    for tool in (vasp.vasp_parse_neb, vasp.vasp_neb_check):
        payload = tool(arguments)
        assert payload["status"] == "partial"
        assert blocker in payload["parser_blockers"]
        if roles is not None:
            assert [row["role"] for row in payload["images"]] == roles
        assert all(row["final_energy_ev"] == -8.0 for row in payload["images"])


def test_monitor_projection_keeps_internal_images_when_endpoints_are_missing(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    monitor = importlib.import_module("servers.remote_monitor_snapshot")
    frame = {"source": "images", "status": "observed", "key": "/work/neb"}
    for declaration in ("IMAGES=2", "IMAGES=1\nIMAGES=2"):
        images = monitor._image_observations([dict(frame, payload=declaration + "\n01\n02\n")])
        assert [(row.image_id, row.role) for row in images] == [("01", "internal"), ("02", "internal")]


def test_vasp_neb_check_remote_uses_the_same_snapshot_observation_contract() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    payload = vasp.vasp_neb_check(
        {
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
        }
    )

    assert payload["contract_version"] == "chem_compute_vasp.neb_observation.v1"
    assert payload["operation"] == "check"
    assert payload["can_promote_to_success"] is False


def test_vasp_validate_incar_profile_remote_uses_snapshot_text() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    payload = vasp.vasp_validate_incar_profile(
        {
            "backend": "remote",
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
            "profile": "neb",
        }
    )

    assert payload["status"] == "ok"
    assert payload["workdir"] == remote_workdir
    assert payload["remote_workdir"] == remote_workdir
    assert payload["transport_receipt"]["execution_location"] == "fixture"
    assert payload["method_profile_declared"] is True


def test_vasp_neb_remote_path_mode_rejects_ambiguous_workdirs_before_snapshot(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_cluster = importlib.import_module("servers.remote_cluster")
    calls: list[str] = []
    monkeypatch.setattr(
        remote_cluster,
        "remote_vasp_monitor_snapshot",
        lambda _arguments: calls.append("called") or {},
    )

    with pytest.raises(ValueError, match="exactly one of workdir or remote_workdir"):
        vasp.vasp_parse_neb(
            {
                "workdir": str(tmp_path),
                "remote_workdir": "/home/gengzi/yzw/vasp/projects/example/neb",
            }
        )

    assert calls == []


@pytest.mark.parametrize(
    ("handler_name", "extra_arguments"),
    [
        ("vasp_parse_neb", {}),
        ("vasp_neb_check", {}),
        ("vasp_validate_incar_profile", {"profile": "neb"}),
    ],
)
@pytest.mark.parametrize(
    ("invalid_arguments", "message"),
    [
        ({}, "exactly one of workdir or remote_workdir"),
        (
            {
                "workdir": "D:/local/neb",
                "remote_workdir": "/home/user/vasp/neb",
            },
            "exactly one of workdir or remote_workdir",
        ),
        (
            {"target": "yzw-cluster", "remote_workdir": "relative/neb"},
            "absolute POSIX path",
        ),
        (
            {
                "backend": "local",
                "target": "yzw-cluster",
                "remote_workdir": "/home/user/vasp/neb",
            },
            "backend=local",
        ),
        (
            {"backend": "remote", "workdir": "D:/local/neb"},
            "backend=remote requires remote_workdir",
        ),
    ],
)
def test_vasp_neb_remote_handlers_reject_invalid_path_modes_before_path_or_snapshot(
    monkeypatch: Any,
    handler_name: str,
    extra_arguments: dict[str, Any],
    invalid_arguments: dict[str, Any],
    message: str,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_cluster = importlib.import_module("servers.remote_cluster")
    path_calls: list[str] = []
    snapshot_calls: list[str] = []

    def forbidden_path(value: object) -> Path:
        path_calls.append(str(value))
        raise AssertionError("invalid remote input must not enter local Path")

    neb_observation = importlib.import_module("servers.vasp_neb_observation")
    monkeypatch.setattr(neb_observation, "Path", forbidden_path)
    monkeypatch.setattr(
        remote_cluster,
        "remote_vasp_monitor_snapshot",
        lambda _arguments: snapshot_calls.append("called") or {},
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        getattr(vasp, handler_name)({**invalid_arguments, **extra_arguments})

    assert path_calls == []
    assert snapshot_calls == []


@pytest.mark.parametrize(
    ("handler_name", "extra_arguments"),
    [
        ("vasp_parse_neb", {}),
        ("vasp_neb_check", {}),
        ("vasp_validate_incar_profile", {"profile": "neb"}),
    ],
)
def test_vasp_neb_remote_handlers_delegate_exactly_one_parser_snapshot(
    monkeypatch: Any,
    handler_name: str,
    extra_arguments: dict[str, Any],
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_cluster = importlib.import_module("servers.remote_cluster")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"
    original = remote_cluster.remote_vasp_monitor_snapshot
    calls: list[dict[str, Any]] = []

    def snapshot_spy(arguments: dict[str, Any]) -> dict[str, Any]:
        calls.append(dict(arguments))
        return original(arguments)

    monkeypatch.setattr(remote_cluster, "remote_vasp_monitor_snapshot", snapshot_spy)

    getattr(vasp, handler_name)(
        {
            "backend": "remote",
            "target": "yzw-cluster",
            "remote_root": str(Path(remote_workdir).parent),
            "remote_workdir": remote_workdir,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
            **extra_arguments,
        }
    )

    assert calls == [
        {
            "target": "yzw-cluster",
            "remote_root": str(Path(remote_workdir).parent),
            "workdirs": [remote_workdir],
            "include_parser_files": True,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
        }
    ]


@pytest.mark.parametrize(
    "resolved_path",
    [
        "/home/gengzi/yzw/vasp/projects/example/neb/01/POTCAR",
        "/home/gengzi/yzw/vasp/projects/example/evil/01/OUTCAR",
    ],
)
def test_vasp_neb_remote_parser_rejects_resolved_file_alias(resolved_path: str) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"
    requested_outcar = f"{remote_workdir}/01/OUTCAR"

    with pytest.raises(ValueError, match="resolved"):
        vasp.vasp_parse_neb(
            {
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "fixture_stdout": remote_neb_parser_fixture(
                    remote_workdir,
                    resolved_overrides={requested_outcar: resolved_path},
                ),
            }
        )


def test_vasp_neb_remote_parser_rejects_image_root_that_conflicts_with_root_parser_files() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"
    resolved_overrides = {
        f"{remote_workdir}/INCAR": "/tmp/INCAR",
        f"{remote_workdir}/runbook.md": "/tmp/runbook.md",
        **{
            f"{remote_workdir}/{image_id}/{name}": f"/tmp/{image_id}/{name}"
            for image_id in ("00", "01", "02")
            for name in ("POSCAR", "CONTCAR", "OSZICAR", "OUTCAR")
        },
    }

    with pytest.raises(ValueError, match="trusted workdir"):
        vasp.vasp_parse_neb(
            {
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "fixture_stdout": remote_neb_parser_fixture(
                    remote_workdir,
                    resolved_overrides=resolved_overrides,
                ),
            }
        )


def test_vasp_validate_incar_profile_remote_rejects_root_parser_alias() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    with pytest.raises(ValueError, match="trusted workdir"):
        vasp.vasp_validate_incar_profile(
            {
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "fixture_stdout": remote_neb_parser_fixture(
                    remote_workdir,
                    resolved_overrides={f"{remote_workdir}/INCAR": "/tmp/INCAR"},
                ),
                "profile": "neb",
            }
        )


@pytest.mark.parametrize(
    "fixture_kwargs",
    [
        {"include_progress": False},
        {"progress_status": "missing"},
        {"progress_resolved_path": "relative/neb"},
        {"duplicate_progress": True},
    ],
)
def test_vasp_neb_remote_parser_fails_closed_without_one_observed_absolute_trusted_workdir(
    fixture_kwargs: dict[str, object],
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    with pytest.raises(ValueError):
        vasp.vasp_parse_neb(
            {
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "fixture_stdout": remote_neb_parser_fixture(remote_workdir, **fixture_kwargs),
            }
        )


def test_vasp_neb_remote_parser_rejects_snapshot_target_mismatch(monkeypatch: Any) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    class TargetMismatchSnapshot:
        @staticmethod
        def model_validate(_payload: object) -> object:
            return type("Snapshot", (), {"target": "other-cluster"})()

    neb_observation = importlib.import_module("servers.vasp_neb_observation")
    monkeypatch.setattr(neb_observation, "MonitorSnapshotReceipt", TargetMismatchSnapshot)

    with pytest.raises(ValueError, match="target does not match"):
        vasp.vasp_parse_neb(
            {
                "backend": "remote",
                "target": "yzw-cluster",
                "remote_workdir": remote_workdir,
                "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
            }
        )


def test_vasp_neb_remote_parser_preserves_blocked_transport_without_images(
    monkeypatch: Any,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_cluster = importlib.import_module("servers.remote_cluster")
    calls: list[str] = []
    monkeypatch.setattr(
        remote_cluster,
        "run_remote_snapshot_process",
        lambda **_kwargs: calls.append("called") or {},
    )

    payload = vasp.vasp_parse_neb(
        {
            "target": "yzw-cluster",
            "remote_workdir": "/etc/chem-compute-neb",
        }
    )

    assert payload["status"] == "blocked"
    assert payload["images"] == []
    assert payload["transport_receipt"]["status"] == "blocked"
    assert calls == []


def test_vasp_neb_remote_parser_exposes_global_stderr_fatal_without_image_misattribution() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"
    fixture = remote_neb_parser_fixture(remote_workdir) + vasp_monitor_frame(
        source="log",
        key=f"{remote_workdir}/vasp.err",
        payload="MPI_Abort invoked by rank 0",
    )

    payload = vasp.vasp_parse_neb(
        {
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "fixture_stdout": fixture,
        }
    )

    assert "mpi_abort" in payload["snapshot_runtime_fatal_markers"]
    assert payload["snapshot_runtime_fatal_status"] == "observed"
    assert "snapshot_runtime_fatal_markers_observed" in payload["parser_blockers"]
    assert all(image["runtime_fatal_status"] == "unknown" for image in payload["images"])
    assert all(
        "snapshot_runtime_fatal_not_attributable_to_image" in image["parser_blockers"]
        for image in payload["images"]
    )


def test_vasp_neb_local_and_remote_handlers_publish_one_top_level_contract(
    tmp_path: Path,
) -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    local_workdir = tmp_path / "neb"
    write_minimal_vasp_input_set(local_workdir)
    for image_id in ("00", "01", "02"):
        image_dir = local_workdir / image_id
        image_dir.mkdir()
        (image_dir / "POSCAR").write_text(
            (local_workdir / "POSCAR").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (image_dir / "OSZICAR").write_text(
            " 1 F= -8.0 E0= -8.0 d E =-.1E-04\n",
            encoding="utf-8",
        )
        (image_dir / "OUTCAR").write_text("bounded incomplete tail\n", encoding="utf-8")
    remote_workdir = "/home/gengzi/yzw/vasp/projects/example/neb"

    local_parse = vasp.vasp_parse_neb({"workdir": str(local_workdir)})
    local_check = vasp.vasp_neb_check({"workdir": str(local_workdir)})
    remote_parse = vasp.vasp_parse_neb(
        {
            "target": "yzw-cluster",
            "remote_workdir": remote_workdir,
            "fixture_stdout": remote_neb_parser_fixture(remote_workdir),
        }
    )

    assert set(local_parse) == set(remote_parse)
    assert set(local_check) == set(remote_parse)
    assert local_parse["contract_version"] == "chem_compute_vasp.neb_observation.v1"
    assert local_parse["operation"] == "parse"
    assert local_check["operation"] == "check"
    assert "barrier" not in local_parse
    assert "observation" not in local_parse


def test_vasp_neb_parser_tools_publish_local_remote_schemas_and_examples() -> None:
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    specs = {spec.name: spec for spec in vasp.tools()}
    expected_path_fields = {
        "workdir",
        "remote_workdir",
        "backend",
        "target",
        "fixture_stdout",
        "timeout_seconds",
    }

    for name in ("vasp_parse_neb", "vasp_neb_check", "vasp_validate_incar_profile"):
        spec = specs[name]
        assert expected_path_fields <= set(spec.input_schema["properties"])
        assert spec.input_schema["additionalProperties"] is False
        assert len(spec.examples) == 2
    assert specs["vasp_parse_neb"].input_schema.get("required", []) == []
    assert specs["vasp_neb_check"].input_schema.get("required", []) == []
    assert specs["vasp_validate_incar_profile"].input_schema["required"] == ["profile"]


def write_neb_poscar(path: Path, symbols: list[str], counts: list[int]) -> None:
    coordinates = []
    atom_count = sum(counts)
    for index in range(atom_count):
        coordinates.append(f"{index * 0.1:.6f} 0.000000 0.000000")
    path.write_text(
        "\n".join(
            [
                "NEB endpoint",
                "1.0",
                "10 0 0",
                "0 10 0",
                "0 0 10",
                " ".join(symbols),
                " ".join(str(item) for item in counts),
                "Cartesian",
                *coordinates,
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_neb_runtime_retry_skill(tmp_path):
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_neb_input_consistency_gate", case="runtime_retry")
    first, retry = tmp_path / "original", tmp_path / "retry"
    for folder in (first, retry):
        write_minimal_vasp_input_set(folder)
        (folder / "INCAR").write_text("IMAGES=8\nEDIFFG=-0.02\nNPAR=2\n")
        for index in range(10):
            image = folder / f"{index:02d}"
            image.mkdir()
            (image / "POSCAR").write_bytes((folder / "POSCAR").read_bytes())
    candidate = retry / "INCAR"
    candidate.write_text(candidate.read_text() + "LSCALAPACK=.FALSE.\n")
    request["arguments"].update(initial_poscar=str(retry / "00/POSCAR"), final_poscar=str(retry / "09/POSCAR"),
                                recovery_source_dir=str(first))
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        assert "vasp" in call_mcp_tool(process, "chem_compute_list_servers", {}, 1)["servers"]
        listing = call_mcp_tool(process, "chem_compute_list_tools", {"selections": {
            "vasp": [request["tool"]], "chem-compute": ["chem_compute_project_submit", "chem_compute_project_prepare"]
        }}, 2)
        assert "recovery_source_dir" in json.dumps(listing) and "stack_limit" in json.dumps(listing)
        result = call_mcp_tool(process, "chem_compute_call_tool", request, 3)["result"]
        assert result["gate_status"] == "PASS", result
        assert result["recovery_comparison"]["unchanged_file_count"] == 13
        assert result["recovery_comparison"]["changed_tags"] == ["LSCALAPACK"]
        candidate.write_text(candidate.read_text().replace("-0.02", "-0.04"))
        (retry / "03/POSCAR").write_text("changed")
        blocked = call_mcp_tool(process, "chem_compute_call_tool", request, 4)["result"]
        assert blocked["gate_status"] == "BLOCK"
        assert "neb_recovery_incar_changed:EDIFFG" in blocked["blockers"]
        assert "neb_recovery_file_changed:03/POSCAR" in blocked["blockers"]


def test_neb_input_gate_blocks_endpoint_atom_count_mismatch(tmp_path: Path) -> None:
    initial = tmp_path / "POSCAR.initial"
    final = tmp_path / "POSCAR.final"
    write_neb_poscar(initial, ["Li", "O"], [1, 1])
    write_neb_poscar(final, ["Li", "O"], [1, 2])
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_neb_input_consistency_gate",
            {
                "initial_poscar": str(initial),
                "final_poscar": str(final),
                "incar": {"IMAGES": 5},
                "neb_images": 5,
            },
        )

        assert payload["gate_status"] == "BLOCK"
        assert "neb_endpoint_atom_count_mismatch" in payload["blockers"]
        assert payload["can_promote_to_success"] is False
    finally:
        process.kill()


def test_neb_input_gate_blocks_species_order_mismatch(tmp_path: Path) -> None:
    initial = tmp_path / "POSCAR.initial"
    final = tmp_path / "POSCAR.final"
    write_neb_poscar(initial, ["Li", "O"], [1, 1])
    write_neb_poscar(final, ["O", "Li"], [1, 1])
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_neb_input_consistency_gate",
            {
                "initial_poscar": str(initial),
                "final_poscar": str(final),
                "incar": {"IMAGES": 5},
                "neb_images": 5,
            },
        )

        assert payload["gate_status"] == "BLOCK"
        assert "neb_endpoint_species_order_mismatch" in payload["blockers"]
    finally:
        process.kill()


def test_neb_input_gate_warns_ibrion_3_without_iopt(tmp_path: Path) -> None:
    initial = tmp_path / "POSCAR.initial"
    final = tmp_path / "POSCAR.final"
    write_neb_poscar(initial, ["Li", "O"], [1, 1])
    write_neb_poscar(final, ["Li", "O"], [1, 1])
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_neb_input_consistency_gate",
            {
                "initial_poscar": str(initial),
                "final_poscar": str(final),
                "incar": {"IMAGES": 5, "IBRION": 3},
                "neb_images": 5,
            },
        )

        assert payload["gate_status"] == "PASS"
        assert "neb_ibrion_3_without_vtst_iopt" in payload["warnings"]
        assert "neb_missing_lclimb" in payload["warnings"]
        assert payload["publication_ready"] is False
    finally:
        process.kill()


def test_vasp_readiness_detects_generic_vasp_submit_script(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "project.vasp").write_text(
        "#!/bin/bash\n#SBATCH -N 1\n#SBATCH -n 32\nmodule load VASP\nvasp_std\n",
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_task_readiness_audit",
            {"workdir": str(tmp_path), "task_family": "static", "stage": "preflight"},
        )

        scheduler = payload["parsed"]["scheduler"]
        assert scheduler["exists"] is True
        assert scheduler["path"].endswith("project.vasp")
        assert scheduler["script_kind"] == "vasp_submit"
        assert "directory.missing_submit_script" not in {
            finding["check_id"] for finding in payload["findings"]
        }
    finally:
        process.kill()


def test_vasp_acceptance_by_family_blocks_missing_result_qualification_refs(
    tmp_path: Path,
) -> None:
    write_completed_vasp_task(tmp_path, task_family="static", logical_task_id="static-clean")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {"workdir": str(tmp_path), "task_family": "static", "profile": "static"},
        )

        assert payload["status"] == "rejected"
        assert "result_qualification_refs_missing" in payload["blockers"]
        gate = payload["result_qualification"]
        assert gate["status"] == "BLOCK"
        assert gate["can_promote_to_success"] is False
        assert gate["can_promote_to_claim_evidence"] is False
        assert gate["publication_ready"] is False
        assert {
            "structure_package_ref",
            "input_bundle_ref",
            "reference_state_ref",
            "evidence_packet_ref",
        }.issubset(set(gate["missing_refs"]))
    finally:
        process.kill()


def test_vasp_acceptance_by_family_blocks_mismatched_result_chain_refs(
    tmp_path: Path,
) -> None:
    write_completed_vasp_task(tmp_path, task_family="static", logical_task_id="static-clean")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {
                "workdir": str(tmp_path),
                "task_family": "static",
                "profile": "static",
                **vasp_result_qualification_refs("wrong-chain"),
                "structure_package_summary": vasp_structure_package_summary("static-clean"),
                "input_bundle_summary": vasp_input_bundle_summary("static-clean"),
                "method_profile_ref": "method-profile:static-clean",
            },
        )

        assert payload["status"] == "rejected"
        assert "result_qualification_chain_mismatch" in payload["blockers"]
        gate = payload["result_qualification"]
        assert gate["status"] == "BLOCK"
        assert "structure_package_ref_mismatch" in gate["blockers"]
        assert "input_bundle_ref_mismatch" in gate["blockers"]
        assert gate["chain_consistency"]["status"] == "BLOCK"
    finally:
        process.kill()


def test_vasp_acceptance_check_accepts_complete_clean_fixture(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=0\nISMEAR=0\nSIGMA=0.05\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: static\n", encoding="utf-8")
    (tmp_path / "OSZICAR").write_text(
        "DAV: 1 -1.0 -1e-7 2e-8\n"
        " 1 F= -.10000000E+01 E0= -.10000000E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "\n".join(
            [
                "vasp.6.2.1",
                "Iteration 1( 1)\naborting loop because EDIFF is reached",
                "free  energy   TOTEN  =       -1.00000000 eV",
                "General timing and accounting informations for this job:",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "vasp.err").write_text("", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_acceptance_check",
                    "arguments": {"workdir": str(tmp_path), "task_type": "static"},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "accepted"
        assert payload["failure_class"] == "converged"
        assert payload["blockers"] == []
        assert payload["profile_summary"]["status"] == "ok"

        family_payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {
                "workdir": str(tmp_path),
                "task_family": "static",
                "profile": "static",
                **vasp_result_qualification_refs("static-clean"),
                "structure_package_summary": vasp_structure_package_summary("static-clean"),
                "input_bundle_summary": vasp_input_bundle_summary("static-clean"),
            },
        )
        assert family_payload["status"] == "accepted"
        assert family_payload["result_qualification"]["status"] == "PASS"
        assert family_payload["can_promote_to_success"] is False
        assert family_payload["can_promote_to_claim_evidence"] is False
        assert family_payload["publication_ready"] is False
    finally:
        process.kill()


def test_vasp_acceptance_check_uses_frequency_profile_without_ionic_accuracy_marker(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-6\nIBRION=5\nNFREE=2\nPOTIM=0.015\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: phonon\n", encoding="utf-8")
    (tmp_path / "OSZICAR").write_text("", encoding="utf-8")
    (tmp_path / "OUTCAR").write_text(
        "vasp.6.2.1\n"
        "frequency dependent dielectric matrix\n"
        "General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    (tmp_path / "vasp.err").write_text("", encoding="utf-8")

    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_check",
            {"workdir": str(tmp_path), "task_type": "frequency"},
        )
        assert payload["status"] == "rejected"
        assert "frequency_acceptance_policy_missing" in payload["blockers"]
        assert payload["missing_outputs"] == []
        assert payload["checks"]["contcar_parseable"] is True
        assert payload["diagnosis"]["convergence"]["mode"] == "frequency_output"
        assert payload["profile_summary"]["profile"] == "phonon"
    finally:
        process.kill()


def test_vasp_acceptance_check_remote_snapshot_uses_remote_backend(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=0\nISMEAR=0\nSIGMA=0.05\n",
        encoding="utf-8",
    )
    (tmp_path / "OSZICAR").write_text(
        "DAV: 1 -1.0 -1e-7 2e-8\n"
        " 1 F= -.10000000E+01 E0= -.10000000E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "\n".join(
            [
                "vasp.6.2.1",
                "Iteration 1( 1)\naborting loop because EDIFF is reached",
                "free energy TOTEN = -1.0 eV",
                "General timing and accounting informations for this job:",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    runbook = tmp_path / "prepared.md"
    runbook.write_text("method_profile: static\n", encoding="utf-8")
    (tmp_path / "vasp.err").write_text("", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        arguments = {
            "backend": "remote",
            "target": "default",
            "workdir": str(tmp_path),
            "task_type": "static",
            "remote_fixture_mode": "local_snapshot",
        }
        missing = call_mcp_tool(process, "vasp_acceptance_check", arguments)
        assert missing["status"] == "rejected"
        assert "runbook_missing_method_profile" in missing["profile_summary"]["blockers"]
        payload = call_mcp_tool(process, "vasp_acceptance_check", {**arguments, "runbook": str(runbook)})
        assert payload["status"] == "accepted"
        assert payload["backend"] == "remote"
        assert payload["source_workdir"] == str(tmp_path)
        assert payload["workdir"] == str(tmp_path)
        assert payload["failure_class"] == "converged"
        assert payload["missing_outputs"] == []
        assert payload["input_summary"]["status"] == "ok"
        assert payload["remote"]["files"]
        assert "D:\\home" not in payload["snapshot_workdir"]
    finally:
        process.kill()


def test_vasp_convergence_classifies_static_scf_and_unknown_ionic_evidence(
    tmp_path: Path,
) -> None:
    tools_mcp = str(ROOT / "tools" / "mcp")
    if tools_mcp not in sys.path:
        sys.path.insert(0, tools_mcp)
    vasp_module = importlib.import_module("servers.vasp")
    static = tmp_path / "static"
    static.mkdir()
    (static / "INCAR").write_text("NSW=0\nEDIFF=1E-6\n", encoding="utf-8")
    (static / "OSZICAR").write_text(
        "DAV: 51 -0.132364192631E+04 -0.48481E-06 0.10103E-06 720 0.140E-04\n",
        encoding="utf-8",
    )
    (static / "OUTCAR").write_text(
        "General timing and accounting informations for this job:\n", encoding="utf-8"
    )
    static_result = vasp_module.vasp_diagnose_convergence(
        {"workdir": str(static), "task_type": "static"}
    )
    assert static_result["convergence"]["status"] == "converged"
    assert static_result["convergence"]["mode"] == "electronic_only"
    assert static_result["convergence"]["thresholds"]["EDIFF"] == 1e-6

    ionic = tmp_path / "ionic"
    ionic.mkdir()
    (ionic / "INCAR").write_text("NSW=100\nEDIFF=1E-6\nEDIFFG=-0.03\n", encoding="utf-8")
    (ionic / "OSZICAR").write_text(" 1 F= -1.0 E0= -1.0 d E =-.1\n", encoding="utf-8")
    (ionic / "OUTCAR").write_text(
        "General timing and accounting informations for this job:\n", encoding="utf-8"
    )
    ionic_result = vasp_module.vasp_diagnose_convergence({"workdir": str(ionic)})
    assert ionic_result["convergence"]["status"] == "unknown"
    assert ionic_result["failure_class"] == "convergence_unknown"


def test_vasp_acceptance_check_auto_remote_for_posix_workdir(
    monkeypatch: Any,
) -> None:
    tools_mcp = str(ROOT / "tools" / "mcp")
    if tools_mcp not in sys.path:
        sys.path.insert(0, tools_mcp)
    vasp_module = importlib.import_module("servers.vasp")
    calls: list[dict[str, Any]] = []

    def fake_snapshot_remote_single_vasp_workdir(**kwargs: Any) -> dict[str, Any]:
        calls.append(dict(kwargs))
        return {"status": "failed", "files": [], "execution": {"status": "fixture"}}

    monkeypatch.setattr(
        importlib.import_module("servers.vasp_campaign_paths"),
        "snapshot_remote_single_vasp_workdir",
        fake_snapshot_remote_single_vasp_workdir,
    )

    payload = vasp_module.vasp_acceptance_check({"workdir": "/home/gengzi/yzw/vasp/projects/task"})

    assert calls
    assert calls[0]["source_workdir"] == "/home/gengzi/yzw/vasp/projects/task"
    assert calls[0]["target"] == "yzw-cluster"
    assert payload["backend"] == "remote"
    assert payload["workdir"] == "/home/gengzi/yzw/vasp/projects/task"
    assert payload["failure_class"] == "remote_snapshot_failed"


def test_vasp_acceptance_check_rejects_stderr_and_nelm(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "OSZICAR").write_text(" RMM: 1 -1.0E+00\n", encoding="utf-8")
    (tmp_path / "OUTCAR").write_text("WARNING: NELM reached before convergence\n", encoding="utf-8")
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "vasp.err").write_text("MPI_Abort called by rank 0\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_acceptance_check",
                    "arguments": {"workdir": str(tmp_path)},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "rejected"
        assert payload["failure_class"] == "stderr_runtime_error"
        assert "stderr_clean" in payload["blockers"]
        assert "no_nelm_reached" in payload["blockers"]
    finally:
        process.kill()


def test_vasp_task_family_check_accepts_adsorption_relax_alias(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nNSW=80\nLDIPOL=.TRUE.\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_task_family_check",
            {
                "workdir": str(tmp_path),
                "task_family": "adsorption_relax",
                "mode": "preflight",
            },
        )
        assert payload["status"] == "ok"
        assert payload["task_family"] == "adsorption"
        assert payload["profile"] == "adsorption"
        assert payload["blockers"] == []
    finally:
        process.kill()


def test_vasp_recommend_task_settings_returns_evidence_backed_selective_dynamics(
    tmp_path: Path,
) -> None:
    write_adsorption_vasp_input_set(tmp_path)
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_recommend_task_settings",
            {
                "workdir": str(tmp_path),
                "task_family": "adsorption_relax",
                "system_type": "slab_adsorbate",
                "structure_path": str(tmp_path / "POSCAR"),
                "surface_axis": "z",
                "adsorbate_indices": [3],
                "method_profile": "pbe_d3_relax",
            },
        )

        assert payload["status"] == "REVIEW"
        assert payload["tool"] == "vasp_recommend_task_settings"
        assert payload["side_effect_level"] == "P0_readonly"
        assert payload["can_apply_automatically"] is False
        selective = payload["recommendation"]["selective_dynamics"]
        assert selective["strategy"] == "no_automatic_layer_constraints"
        assert selective["fixed_atom_indices"] == []
        assert selective["mobile_atom_indices"] == [1, 2, 3]
        assert "no_mobile_support_layer_review_constraints" in payload["warnings"]
        assert selective["requires_user_review"] is True
        assert payload["recommendation"]["incar"]["NSW"]["recommended"] == "80"
        assert payload["recommendation"]["kpoints"]["mesh"][2] == 1
        assert any(
            ref["source_type"] == "official_documentation" for ref in payload["evidence_refs"]
        )
        assert "structure_axis_inferred_from_poscar" in payload["assumptions"]
        assert payload["application_plan"]["writes_files"] is False

        zero_based = call_mcp_tool(
            process,
            "vasp_recommend_task_settings",
            {
                "workdir": str(tmp_path),
                "task_family": "adsorption_relax",
                "system_type": "slab_adsorbate",
                "structure_path": str(tmp_path / "POSCAR"),
                "surface_axis": "z",
                "adsorbate_indices": [2],
                "atom_indices_index_base": 0,
                "method_profile": "pbe_d3_relax",
            },
        )
        zero_based_selective = zero_based["recommendation"]["selective_dynamics"]
        assert zero_based_selective["adsorbate_indices"] == [3]
        assert zero_based_selective["mobile_atom_indices"] == [1, 2, 3]
        assert zero_based_selective["fixed_atom_indices"] == []
        assert "input_atom_indices_are_zero_based_and_converted_to_one_based" in (
            zero_based["assumptions"]
        )
    finally:
        process.kill()


def test_vasp_task_family_check_neb_detects_ready_fixture(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nIMAGES=1\nIBRION=3\nPOTIM=0.1\nLCLIMB=.TRUE.\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: neb\n", encoding="utf-8")
    for image in ["00", "01", "02"]:
        image_dir = tmp_path / image
        image_dir.mkdir()
        (image_dir / "POSCAR").write_text(
            (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (image_dir / "OUTCAR").write_text("force on ions\n", encoding="utf-8")
    (tmp_path / "neb.dat").write_text("0 0.0\n1 0.1\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "vasp_neb_check", "arguments": {"workdir": str(tmp_path)}},
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["contract_version"] == "chem_compute_vasp.neb_observation.v1"
        assert payload["operation"] == "check"
        assert [image["image_id"] for image in payload["images"]] == ["00", "01", "02"]
        assert payload["status"] == "partial"
        assert payload["can_promote_to_success"] is False
    finally:
        process.kill()


def test_vasp_task_family_check_aimd_rejects_missing_trajectory(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=100\nPOTIM=1.0\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_task_family_check",
                    "arguments": {"workdir": str(tmp_path), "task_family": "aimd"},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "needs_attention"
        assert "missing_aimd_trajectory_or_energy_output" in payload["blockers"]
    finally:
        process.kill()


def test_vasp_task_family_check_static_requires_static_outputs_not_relax_rules(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nNSW=0\n", encoding="utf-8")
    (tmp_path / "OSZICAR").write_text(
        " 1 F= -.10000000E+01 E0= -.10000000E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "\n".join(["vasp.6.2.1", "General timing and accounting informations for this job:"]),
        encoding="utf-8",
    )
    (tmp_path / "vasp.err").write_text("", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        missing_energy = call_mcp_tool(
            process,
            "vasp_task_family_check",
            {"workdir": str(tmp_path), "task_family": "static"},
            1,
        )
        assert missing_energy["status"] == "needs_attention"
        assert "static_energy_unparseable" in missing_energy["blockers"]
        assert "static_electronic_convergence_unverified" in missing_energy["blockers"]
        assert "relax_requires_ionic_steps" not in missing_energy["blockers"]

        (tmp_path / "OSZICAR").write_text(
            "DAV: 1 -1.0 -1e-7 2e-8\n1 F= -1.0 E0= -1.0 d E = -1e-6\n",
            encoding="utf-8",
        )
        (tmp_path / "OUTCAR").write_text(
            "\n".join(
                [
                    "vasp.6.2.1",
                    "Iteration 1( 1)\naborting loop because EDIFF is reached",
                    "free  energy   TOTEN  =       -1.00000000 eV",
                    "General timing and accounting informations for this job:",
                ]
            ),
            encoding="utf-8",
        )
        accepted = call_mcp_tool(
            process,
            "vasp_task_family_check",
            {"workdir": str(tmp_path), "task_family": "static"},
            2,
        )
        assert accepted["status"] == "ok"
        assert accepted["details"]["normal_termination"] is True
        assert accepted["details"]["energy_ev"] == -1.0
    finally:
        process.kill()


def test_vasp_task_family_check_charge_post_accepts_bader_artifacts(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("ENCUT=400\nEDIFF=1E-5\nLAECHG=.TRUE.\n", encoding="utf-8")
    for name in ["CHGCAR", "AECCAR0", "AECCAR2"]:
        (tmp_path / name).write_text("grid fixture\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_charge_post_check",
                    "arguments": {"workdir": str(tmp_path)},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "ok"
        assert payload["details"]["artifacts"] == ["CHGCAR", "AECCAR0", "AECCAR2"]
    finally:
        process.kill()


def test_vasp_real_family_parsers_extract_core_metrics(tmp_path: Path) -> None:
    neb = tmp_path / "neb"
    write_minimal_vasp_input_set(neb)
    for image, energy, force in [("00", 0.0, 0.01), ("01", 0.4, 0.03), ("02", 0.1, 0.02)]:
        image_dir = neb / image
        image_dir.mkdir()
        (image_dir / "POSCAR").write_text(
            (neb / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (image_dir / "OSZICAR").write_text(
            f" 1 F= {energy:.6E} E0= {energy:.6E} d E =-.1E-04\n", encoding="utf-8"
        )
        (image_dir / "OUTCAR").write_text(f" 0 0 0 0 0 {force}\n", encoding="utf-8")
    (neb / "neb.dat").write_text("0.0 0.0\n0.5 0.4\n1.0 0.1\n", encoding="utf-8")

    dos = tmp_path / "dos"
    write_minimal_vasp_input_set(dos)
    (dos / "DOSCAR").write_text(
        "\n".join(["h"] * 5 + ["10 -10 3 5.5 1", "-1 0.1", "0 0.2", "1 0.3"]), encoding="utf-8"
    )
    (dos / "EIGENVAL").write_text(
        "\n".join(["h"] * 5 + ["2 1 2", "0 0 0 1", "1 4.0 1.0", "2 6.0 0.0"]),
        encoding="utf-8",
    )
    (dos / "PROCAR").write_text("procar\n", encoding="utf-8")

    aimd = tmp_path / "aimd"
    write_minimal_vasp_input_set(aimd)
    (aimd / "XDATCAR").write_text(
        "Direct configuration= 1\nDirect configuration= 2\n", encoding="utf-8"
    )
    (aimd / "OSZICAR").write_text("1 T= 300.0 E= -10.0\n2 T= 305.0 E= -9.5\n", encoding="utf-8")

    phonon = tmp_path / "phonon"
    write_minimal_vasp_input_set(phonon)
    (phonon / "FORCE_CONSTANTS").write_text("fc\n", encoding="utf-8")
    (phonon / "phonopy.yaml").write_text("frequency: -1.25\nfrequency: 2.5\n", encoding="utf-8")

    eos = tmp_path / "eos"
    write_minimal_vasp_input_set(eos)
    for label, volume, energy in [("vol_0", 10.0, -1.0), ("vol_1", 11.0, -1.1)]:
        directory = eos / label
        directory.mkdir()
        (directory / "OUTCAR").write_text(
            f"volume of cell : {volume}\nfree  energy   TOTEN  = {energy} eV\nin kB 1 2 3 4 5 6\n",
            encoding="utf-8",
        )

    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        calls = [
            ("vasp_parse_neb", {"workdir": str(neb)}),
            ("vasp_parse_dos_band", {"workdir": str(dos)}),
            ("vasp_parse_aimd", {"workdir": str(aimd)}),
            ("vasp_parse_phonon", {"workdir": str(phonon)}),
            ("vasp_parse_elastic_eos", {"workdir": str(eos)}),
        ]
        payloads = {}
        for name, args in calls:
            response = mcp_request(
                process,
                {
                    "jsonrpc": "2.0",
                    "id": len(payloads) + 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                },
            )
            payloads[name] = json.loads(response["result"]["content"][0]["text"])
        neb_payload = payloads["vasp_parse_neb"]
        assert neb_payload["contract_version"] == "chem_compute_vasp.neb_observation.v1"
        assert neb_payload["operation"] == "parse"
        assert (
            next(
                image["final_energy_ev"]
                for image in neb_payload["images"]
                if image["image_id"] == "01"
            )
            == 0.4
        )
        assert "barrier" not in neb_payload
        assert neb_payload["can_promote_to_success"] is False
        assert payloads["vasp_parse_dos_band"]["fermi_energy"] == 5.5
        assert payloads["vasp_parse_dos_band"]["band_gap"] == 2.0
        assert payloads["vasp_parse_aimd"]["temperature_drift"] == 5.0
        assert payloads["vasp_parse_phonon"]["imaginary_mode_count"] == 1
        assert payloads["vasp_parse_elastic_eos"]["fit_input"][0]["volume"] == 10.0
    finally:
        process.kill()


def test_neb_report_skill(tmp_path):
    from openpyxl import load_workbook
    from PIL import Image

    profile = tmp_path / "neb.dat"
    profile.write_text("0 0\n1 0.4\n2 0.1\n3 0.3\n4 -0.2\n")
    for i, x in enumerate([0.1, 0.2, 0.18, 0.3, 0.4]):
        directory = tmp_path / f"{i:02d}"
        directory.mkdir()
        (directory / ("POSCAR" if i in (0, 4) else "CONTCAR")).write_text(
            f"H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\nDirect\n{x} 0 0\n"
        )
        (directory / "OUTCAR").write_text(
            "NEB: LCLIMB T\nNEB: forces: par spring, perp REAL, dneb 0 0.12 0\nFORCES: max atom, RMS 0.14 0.1\n"
        )
    request = skill_example("chem-vasp-real-compute-runbook", "vtst_neb_summarize", case="export_band")
    request["arguments"]["workdir"] = str(tmp_path)
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        result = call_mcp_tool(process, "chem_compute_call_tool", request, 1)["result"]
        assert result["status"] == "ok", result
        assert result["reaction_energy_ev"] == -0.2 and result["path_quality"]["possible_multistep"]
        assert result["geometry_review"]["backward_turn_indices"] == [1, 2]
        assert result["images"][1]["recent_perpendicular_and_optimizer_ev_per_ang"] == [[0.12, 0.14]]
        folder = tmp_path / "neb-report"
        candidate = result["geometry_review"]["candidate_review"]
        assert candidate["force_frame"] == candidate["input_constraints"] == "unavailable"
        assert not candidate["energy_binding_verified"] and not candidate["saddle_verified"]
        assert (folder / "TS-candidate.vasp").read_bytes() == (tmp_path / "01/CONTCAR").read_bytes()
        book = load_workbook(folder / "profile.xlsx")
        assert book.active["D3"].value == "=C3-$C$2" and book.active["C3"].value == 0.4
        assert (folder / "profile.pdf").read_bytes().startswith(b"%PDF")
        with Image.open(folder / "profile.png") as image:
            assert image.width > 6400 and image.height > 4900
        assert call_mcp_tool(process, "chem_compute_call_tool", request, 2)["result"]["status"] == "blocked"

        # Preview a mismatched post-update geometry without touching the report.
        preview = skill_example("chem-vasp-real-compute-runbook", "vtst_neb_summarize", case="sampled_profile")
        preview["arguments"]["workdir"] = str(tmp_path)
        (tmp_path / "01/OUTCAR").write_text(
            " POSITION TOTAL-FORCE (eV/Angst)\n ---\n 2.45 0 0 0.01 0 0\n ---\n"
        )
        mismatch = call_mcp_tool(process, "chem_compute_call_tool", preview, 3)["result"]
        assert mismatch["relative_energies_ev"] == result["relative_energies_ev"]
        screen = mismatch["geometry_review"]
        assert "ts_candidate" not in screen
        check = screen["candidate_review"]
        assert check["image"] == "01" and check["sha256"] == candidate["sha256"]
        assert check["blockers"] == ["candidate_force_frame_mismatch"]
        assert check["maximum_position_difference_angstrom"] == pytest.approx(0.45)
        assert check["atom_1based"] == 1


def test_sampled_candidate_respects_fixed_direct_axes_and_periodic_images(tmp_path: Path):
    from _mcp_router_helpers import load_mcp_module

    summarize = load_mcp_module("mcp_vaspkit_tools").vtst_neb_summarize
    (tmp_path / "neb.dat").write_text("0 0\n1 0.5\n2 0.1\n")
    header = "H\n1\n10 0 0\n2 10 0\n0 0 10\nH\n1\nSelective dynamics\n"
    for image in range(3):
        folder = tmp_path / f"{image:02d}"
        folder.mkdir()
        (folder / "POSCAR").write_text(header + f"Direct\n0.2 {image * 0.2} 0 F T F\n")
    middle = tmp_path / "01"
    (middle / "OUTCAR").write_text(" POSITION TOTAL-FORCE\n ---\n 2.2 1 0 0 0 0\n ---\n")

    def screen(row):
        (middle / "CONTCAR").write_text(header + "Cartesian\n" + row + "\n")
        return summarize({"workdir": str(tmp_path)})["geometry_review"]

    # A 1 A displacement along y also changes Cartesian x in this cell;
    # x includes an extra full lattice vector relative to the force table.
    valid = screen("12.2 1 0 F T F")
    assert valid["ts_candidate"]["image"] == "01"
    assert valid["candidate_review"]["input_constraints"] == "consistent"
    assert valid["candidate_review"]["force_frame"] == "matching_positions"
    flags = screen("12.2 1 0 T T T")
    assert "ts_candidate" not in flags
    assert flags["candidate_review"]["blockers"] == ["candidate_constraint_mismatch"]
    (middle / "OUTCAR").unlink()
    shifted = screen("12.3 1 0 F T F")
    assert "ts_candidate" not in shifted
    assert shifted["candidate_review"]["blockers"] == ["candidate_fixed_coordinate_moved"]
    assert shifted["candidate_review"]["moved_atoms_1based"] == [1]


def test_vtst_profile_columns_and_final_forces_agree_across_routes(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="# 2 distance 3 energy\n0 0 0 0 0\n1 1.3 4D-1 -0.04 1\n2 2.7 0.1 0 2\n",
    )
    noise = "unrelated 0 0 0 10 20 30\n" * 50000
    (tmp_path / "01/OUTCAR").write_text(
        "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 1.0\n---\n"
        + noise + "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0 0 0.02\n---\n" + noise,
        encoding="utf-8",
    )
    (tmp_path / "02/OUTCAR").write_text("0 0 0 10 20 30\n", encoding="utf-8")
    vasp = import_vasp_server()
    native = vasp.parse_neb_result(tmp_path)
    assert native["broken_images"] == ["02"]
    request = skill_example("chem-vasp-real-compute-runbook", "vtst_neb_summarize",
                            case="sampled_profile")
    request["arguments"]["workdir"] = str(tmp_path)
    with start_mcp_server("compute") as process:
        initialize_mcp(process)
        vtst = call_mcp_tool(process, "chem_compute_call_tool", request, 1)["result"]
        for summary in (native, vtst):
            assert summary["barrier"] == pytest.approx(0.4)
            assert summary["reverse_barrier"] == pytest.approx(0.3)
            assert summary["barrier_unit"] == "eV"
            assert summary["path_quality"]["highest_image_indices"] == [1]
            assert summary["path_quality"]["adjacent_spacing"] == pytest.approx([1.3, 1.4])
            assert summary["path_quality"]["scientific_qualification_passed"] is False
            assert summary["neb_dat"]["points"][1]["reaction_coordinate"] == 1.3
            assert summary["neb_dat"]["points"][1]["tangent_force_ev_per_ang"] == -0.04
            assert summary["images"][1]["max_force"] == pytest.approx(0.02)
            assert summary["images"][2]["max_force"] is None
        for index, row in enumerate(("1 1.3 **** -0.04", "1 1.3 NaN 0", "2 1.3 0.4 0",
                                     "1 1.3 0.4", "1 1.3"), start=2):
            (tmp_path / "neb.dat").write_text(f"0 0 0 0\n{row}\n2 2.7 0.1 0\n", encoding="utf-8")
            result = call_mcp_tool(process, "chem_compute_call_tool", request, index)["result"]
            assert result["status"] == "partial"
            assert result["barrier"] is None and result["parser_blockers"]
            assert vasp.parse_neb_result(tmp_path)["barrier"] is None


def test_vasp_neb_parser_reports_broken_image_reasons(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text("IMAGES=1\n", encoding="utf-8")
    for image, energy in [("00", 0.0), ("01", 0.4), ("02", 0.1)]:
        image_dir = tmp_path / image
        image_dir.mkdir()
        (image_dir / "POSCAR").write_text(
            (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
        )
        if image != "02":
            (image_dir / "OSZICAR").write_text(
                f" 1 F= {energy:.6E} E0= {energy:.6E} d E =-.1E-04\n",
                encoding="utf-8",
            )
        if image == "00":
            (image_dir / "OUTCAR").write_text(
                "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0.0 0.0 0.02\n---\n",
                encoding="utf-8",
            )
        elif image == "01":
            (image_dir / "OUTCAR").write_text(
                "OUTCAR started without a force block\n", encoding="utf-8"
            )
    (tmp_path / "neb.dat").write_text("0.0 0.0\n0.5 0.4\n1.0 0.1\n", encoding="utf-8")
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["barrier"] == 0.4
    assert payload["status"] == "partial"
    assert payload["broken_images"] == ["01", "02"]
    assert payload["images"][0]["outcar_summary"]["status"] == "ok"
    assert payload["image_break_reasons"]["01"] == ["missing_max_force"]
    assert payload["image_break_reasons"]["02"] == [
        "missing_oszicar",
        "missing_outcar",
        "missing_energy",
        "missing_max_force",
    ]


def test_vasp_neb_parser_marks_empty_energy_profile_partial(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="",
    )
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")

    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["barrier"] is None
    assert "neb_energy_profile_incomplete" in payload["parser_blockers"]


def test_vasp_neb_parser_accepts_complete_image_and_energy_profile(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")

    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "ok"
    assert payload["barrier"] == 0.4
    assert payload["broken_images"] == []


def test_vasp_neb_parser_accepts_99_intermediate_images(tmp_path: Path) -> None:
    energies = tuple((f"{image:02d}", float(image)) for image in range(101))
    neb_dat = "".join(f"{image} {float(image)}\n" for image in range(101))
    write_neb_parser_fixture(tmp_path, image_energies=energies, neb_dat=neb_dat)
    (tmp_path / "INCAR").write_text("IMAGES=99\n", encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["parser_blockers"] == []
    assert payload["broken_images"] == []
    assert payload["status"] == "ok"
    assert payload["image_count"] == 101
    assert payload["images"][-1]["image"] == "100"


def test_vasp_neb_parser_rejects_missing_image_sequence_number(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("02", 0.4), ("03", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")

    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["barrier"] is None
    assert "neb_image_sequence_incomplete" in payload["parser_blockers"]


def test_vasp_neb_parser_rejects_short_force_table_without_nions(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    two_atom_poscar = "\n".join(
        [
            "H pair",
            "1.0",
            "10 0 0",
            "0 10 0",
            "0 0 15",
            "H",
            "2",
            "Cartesian",
            "0 0 0",
            "1 0 0",
        ]
    )
    for image in ("00", "01", "02"):
        (tmp_path / image / "POSCAR").write_text(two_atom_poscar, encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["images"][0]["max_force"] == pytest.approx(0.02)
    assert payload["image_break_reasons"]["00"] == ["force_table_atom_count_mismatch"]


def test_vasp_neb_parser_accepts_vasp4_poscar_and_complete_force_table(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    two_atom_vasp4_poscar = "\n".join(
        [
            "H pair",
            "1.0",
            "10 0 0",
            "0 10 0",
            "0 0 15",
            "2",
            "Cartesian",
            "0 0 0",
            "1 0 0",
        ]
    )
    two_atom_outcar = "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0.0 0.0 0.01\n0 0 0 0.0 0.0 0.02\n---\n"
    for image in ("00", "01", "02"):
        (tmp_path / image / "POSCAR").write_text(two_atom_vasp4_poscar, encoding="utf-8")
        (tmp_path / image / "OUTCAR").write_text(two_atom_outcar, encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "ok"
    assert payload["images"][0]["max_force"] == pytest.approx(0.02)


def test_vasp_neb_parser_rejects_vasp4_short_force_table_without_nions(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    two_atom_vasp4_poscar = "\n".join(
        ["H pair", "1.0", "10 0 0", "0 10 0", "0 0 15", "2", "Cartesian", "0 0 0", "1 0 0"]
    )
    one_atom_force_table = "TOTAL-FORCE (eV/Angst)\n---\n0 0 0 0.0 0.0 0.02\n---\n"
    for image in ("00", "01", "02"):
        (tmp_path / image / "POSCAR").write_text(two_atom_vasp4_poscar, encoding="utf-8")
        (tmp_path / image / "OUTCAR").write_text(one_atom_force_table, encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["image_break_reasons"]["00"] == ["force_table_atom_count_mismatch"]


def test_vasp_neb_parser_blocks_unreadable_poscar_atom_count(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    (tmp_path / "01" / "POSCAR").write_text("malformed POSCAR\n", encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["image_break_reasons"]["01"] == ["poscar_atom_count_unavailable"]


@pytest.mark.parametrize(
    "neb_dat",
    (
        "0.1 0.0\n1.0 0.4\n2.0 0.1\n",
        "0.0 0.0\n1.0 0.4\n0.5 0.1\n",
        "0.0 0.0\n1.0 0.4\n1.0 0.1\n",
    ),
    ids=("nonzero-start", "descending-coordinate", "duplicate-coordinate"),
)
def test_vasp_neb_parser_rejects_invalid_reaction_coordinate(tmp_path: Path, neb_dat: str) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat=neb_dat,
    )

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["barrier"] is None
    assert "neb_reaction_coordinate_invalid" in payload["parser_blockers"]


def test_vasp_neb_parser_rejects_image_count_mismatched_with_incar(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    (tmp_path / "INCAR").write_text("IMAGES=2\n", encoding="utf-8")

    sys.path.insert(0, str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    payload = vasp.parse_neb_result(tmp_path)

    assert payload["status"] == "partial"
    assert payload["barrier"] is None
    assert "neb_image_count_mismatch" in payload["parser_blockers"]


def test_vasp_neb_acceptance_rejects_empty_energy_profile(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="",
    )
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nIMAGES=1\nIBRION=3\nPOTIM=0.1\nLCLIMB=.TRUE.\n",
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {"workdir": str(tmp_path), "task_family": "neb", "profile": "neb"},
        )

        assert payload["status"] == "rejected"
        assert payload["parser_result"]["status"] == "partial"
        assert "neb_parser_result_incomplete" in payload["blockers"]

        (tmp_path / "neb.dat").write_text("0 0.0\n1 0.4\n2 0.1\n", encoding="utf-8")
        (tmp_path / "01" / "OUTCAR").write_text(
            "OUTCAR started without a complete force block\n", encoding="utf-8"
        )
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {"workdir": str(tmp_path), "task_family": "neb", "profile": "neb"},
            request_id=2,
        )

        assert payload["status"] == "rejected"
        assert payload["parser_result"]["status"] == "partial"
        assert payload["parser_result"]["image_break_reasons"]["01"] == ["missing_max_force"]
        assert "neb_parser_result_incomplete" in payload["blockers"]
    finally:
        process.kill()


def test_vasp_neb_acceptance_rejects_image_count_mismatch(tmp_path: Path) -> None:
    write_neb_parser_fixture(
        tmp_path,
        image_energies=(("00", 0.0), ("01", 0.4), ("02", 0.1)),
        neb_dat="0 0.0\n1 0.4\n2 0.1\n",
    )
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nIMAGES=2\nIBRION=3\nPOTIM=0.1\nLCLIMB=.TRUE.\n",
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {"workdir": str(tmp_path), "task_family": "neb", "profile": "neb"},
        )

        assert payload["status"] == "rejected"
        assert payload["parser_result"]["status"] == "partial"
        assert payload["parser_result"]["barrier"] is None
        assert "neb_parser_result_incomplete" in payload["blockers"]
        assert "neb_image_count_mismatch" in payload["parser_result"]["parser_blockers"]
    finally:
        process.kill()


def test_vaspkit_and_native_summaries_require_complete_tables(tmp_path: Path) -> None:
    eigen = tmp_path / "EIGENVAL"
    dos = tmp_path / "DOSCAR"
    header = "header\n" * 5
    table = header + "2 1 2\n0 0 0 1\n1 -5.0 -4.0 1 1\n2 2.0 3.0 0 0\n"
    eigen.write_text(table)
    dos.write_text(header + "10 -10 2 5.5 1\n0 1 2 0 0\n1 2 3 0 0\nprojected\n")
    args = {"workdir": str(tmp_path)}
    request = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_dos_band",
                            case="static_eigenvalues")
    request["arguments"].update(args)
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)

        def read(tool, index):
            payload = {"server": "vaspkit-vtst", "tool": tool, "arguments": args} if tool else request
            return call_mcp_tool(proc, "chem_compute_call_tool", payload, index)["result"]

        native = read(None, 1)
        kit = read("vaspkit_band_postprocess", 2)["summary"]
        assert kit["row_count"] == 2
        for result in (native, kit):
            assert result["band_gap"] == 7
            assert result["fundamental_band_gap"] == 6
            assert result["energy_unit"] == "eV"
        assert read("vaspkit_dos_postprocess", 3)["summary"]["point_count"] == 2
        for i, bad in enumerate((table[:-15], table.replace("-4.0", "****"),
                                 table.replace("2 1 2", "2 1000000000 2")), start=4):
            eigen.write_text(bad)
            result = read("vaspkit_band_postprocess", i)
            assert result["status"] == "partial"
            assert result["summary"]["band_gap"] is None
            assert result["summary"]["vbm"] is None
        assert import_vasp_server().parse_eigenval(eigen)["band_gap"] is None
        eigen.write_text(table)
        dos.write_text(header + "10 -10 2 5.5 1\n0 1 2\n10 -10 2 5.5 1\n1 2 3\n")
        result = read("vaspkit_dos_postprocess", 8)
        assert result["status"] == "partial"
        assert result["summary"]["point_count"] == 1
        assert result["summary"]["fermi_energy"] is None
        native = read(None, 9)
        assert native["parser_blockers"] == ["doscar_total_table_incomplete"]
        assert native["band_gap"] == 7


def test_vasp_dos_band_parser_handles_spin_eigenval_and_procar_summary(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "DOSCAR").write_text(
        "\n".join(["h"] * 5 + ["10 -10 3 5.5 1", "-1 0.1", "0 0.2", "1 0.3"]),
        encoding="utf-8",
    )
    (tmp_path / "EIGENVAL").write_text(
        "\n".join(
            [
                "h",
                "h",
                "h",
                "h",
                "h",
                "4 1 2",
                "0 0 0 1",
                "1 4.0 4.5 1.0 1.0",
                "2 6.0 6.5 0.0 0.0",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "PROCAR").write_text(
        "# of k-points:     1         # of bands:     2         # of ions:     3\n"
        "ion      s      p      d      tot\n"
        "tot    0.1    0.2    0.3    0.6\n",
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "vasp_parse_dos_band", "arguments": {"workdir": str(tmp_path)}},
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["spin_channels"] == 2
        assert payload["band_gap"] == 2.0
        assert payload["spin_band_gaps"] == {"up": 2.0, "down": 2.0}
        assert payload["procar_summary"]["kpoint_count"] == 1
        assert payload["procar_summary"]["band_count"] == 2
        assert payload["procar_summary"]["has_projection_weights"] is True
    finally:
        process.kill()


def test_vasp_profile_validation_and_recovery_advice(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=60\nIBRION=2\nISIF=2\nEDIFFG=-0.03\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: relax\n", encoding="utf-8")
    (tmp_path / "OUTCAR").write_text("WARNING: NELM reached before convergence\n", encoding="utf-8")
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "CHGCAR").write_text("chg\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_validate_incar_profile",
                    "arguments": {"workdir": str(tmp_path), "profile": "relax"},
                },
            },
        )
        profile_payload = json.loads(response["result"]["content"][0]["text"])
        assert profile_payload["status"] == "ok"
        assert profile_payload["method_profile_declared"] is True

        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "vasp_recovery_advice", "arguments": {"workdir": str(tmp_path)}},
            },
        )
        recovery_payload = json.loads(response["result"]["content"][0]["text"])
        assert recovery_payload["restart_eligible"] is True
        assert any("NELM" in item for item in recovery_payload["recommendations"])
    finally:
        process.kill()


def test_vasp_profile_validation_rejects_conflicting_runbook_and_bad_combinations(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=5\nICHARG=2\nLORBIT=11\nISMEAR=0\nSIGMA=-0.1\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: relax\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_validate_incar_profile",
                    "arguments": {"workdir": str(tmp_path), "profile": "dos"},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "invalid"
        assert payload["declared_profiles"] == ["relax"]
        assert "runbook_method_profile_conflict" in payload["blockers"]
        assert "nsw_value_not_allowed" in payload["blockers"]
        assert "icharg_value_not_allowed" in payload["blockers"]
        assert "sigma_must_be_nonnegative" in payload["blockers"]
    finally:
        process.kill()


def test_vasp_acceptance_check_rejects_method_profile_conflict(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=0\nISMEAR=0\nSIGMA=0.05\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text("method_profile: relax\n", encoding="utf-8")
    (tmp_path / "OSZICAR").write_text(
        " 1 F= -.10000000E+01 E0= -.10000000E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "reached required accuracy - stopping structural energy minimisation\n"
        "free  energy   TOTEN  =      -1.000000 eV\n"
        "General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "vasp_acceptance_check",
                    "arguments": {"workdir": str(tmp_path), "task_type": "static"},
                },
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["status"] == "rejected"
        assert "method_profile_valid" in payload["blockers"]
        assert "runbook_method_profile_conflict" in payload["profile_summary"]["blockers"]
    finally:
        process.kill()


def test_vasp_task_readiness_audit_reports_full_checklist_and_structured_risks(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=80\nIBRION=2\nISIF=2\n",
        encoding="utf-8",
    )
    (tmp_path / "KPOINTS").write_text(
        "Gamma\n0\nGamma\n3 3 2\n0 0 0\n",
        encoding="utf-8",
    )
    (tmp_path / "POSCAR").write_text(
        "\n".join(
            [
                "O on H slab",
                "1.0",
                "6 0 0",
                "0 6 0",
                "0 0 10",
                "H O",
                "1 1",
                "Cartesian",
                "0 0 0",
                "0 0 1.0",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "POTCAR").write_text(
        "VRHFIN =O: p4\nENMAX = 400; ENMIN = 300\nVRHFIN =H: s1\nENMAX = 250; ENMIN = 200\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text(
        "method_profile: adsorption\ntask_family: adsorption\n",
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        catalog = call_mcp_tool(process, "vasp_rule_catalog", {}, 1)
        assert catalog["section_count"] == 26
        assert "directory_integrity" in catalog["section_ids"]
        assert "risk_output" in catalog["section_ids"]

        payload = call_mcp_tool(
            process,
            "vasp_task_readiness_audit",
            {"workdir": str(tmp_path), "task_family": "adsorption", "stage": "acceptance"},
            2,
        )
        assert payload["status"] in {"BLOCK", "FAIL"}
        assert payload["coverage"]["section_count"] == 26
        assert payload["risk_levels"] == [
            "PASS",
            "WARN",
            "REVIEW",
            "BLOCK",
            "FAIL",
            "RUNNING",
            "PENDING",
        ]

        check_ids = {finding["check_id"] for finding in payload["findings"]}
        assert "potcar.symbol_order_mismatch" in check_ids
        assert "kpoints.slab_z_not_one" in check_ids
        assert "adsorption.missing_site_provenance" in check_ids
        assert "directory.missing_output.OUTCAR" in check_ids
        assert "provenance.missing_stage_id" in check_ids
        for finding in payload["findings"]:
            assert {"evidence_file", "actual_value", "expected_rule", "impact"}.issubset(finding)
    finally:
        process.kill()


def test_vasp_task_readiness_audit_static_acceptance_does_not_require_relax_accuracy(
    tmp_path: Path,
) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=0\nIBRION=-1\nISMEAR=0\nSIGMA=0.05\nLCHARG=.TRUE.\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "\n".join(
            [
                "vasp.6.2.1",
                "free  energy   TOTEN  =      -1.234567 eV",
                "General timing and accounting informations for this job:",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "OSZICAR").write_text(
        " 1 F= -.12345670E+01 E0= -.12345670E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "CHGCAR").write_text("charge grid\n", encoding="utf-8")
    (tmp_path / "vasp.err").write_text("", encoding="utf-8")
    (tmp_path / "slurm.sh").write_text(
        "#!/bin/bash\n#SBATCH -N 1\n#SBATCH -n 16\n#SBATCH -t 00:10:00\n"
        "module load VASP\nsrun vasp_std\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text(
        "\n".join(
            [
                "stage_id: stage-static-001",
                "logical_item: static-energy",
                "parent_stage: stage-relax-001",
                "input_source: accepted CONTCAR",
                "job_id: 12345",
                "node: test-node",
                "submitted_at: 2026-06-27T00:00:00Z",
                "completed_at: 2026-06-27T00:05:00Z",
                "runtime: 00:05:00",
                "method_profile: static",
                "task_family: static",
                "energy_unit: eV",
                "energy_source: static",
                "clean_parent_reference: clean-parent",
                "gas_reference: gas-reference",
                "adsorption_energy_formula: E_ads = E_total - E_clean - E_gas",
            ]
        ),
        encoding="utf-8",
    )
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_task_readiness_audit",
            {"workdir": str(tmp_path), "task_family": "static", "stage": "acceptance"},
            1,
        )
        check_ids = {finding["check_id"] for finding in payload["findings"]}
        assert "static.required_accuracy_missing" not in check_ids
        assert payload["sections"]["static_acceptance"]["status"] in {"PASS", "WARN", "REVIEW"}
        assert payload["parsed"]["outcar"]["toten"] == -1.234567
    finally:
        process.kill()


def test_vasp_task_readiness_audit_band_requires_line_mode_kpoints(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "CHGCAR").write_text("charge grid\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_task_readiness_audit",
            {"workdir": str(tmp_path), "task_family": "band", "stage": "preflight"},
            1,
        )
        check_ids = {finding["check_id"] for finding in payload["findings"]}
        assert payload["requested_task_family"] == "band"
        assert payload["task_family"] == "dos_band"
        assert "kpoints.band_not_line_mode" in check_ids
        assert any(
            item["section"] == "kpoints" and item["owner_mcp"] == "chem-vaspkit-vtst"
            for item in payload["recommended_followup_tools"]
        )
    finally:
        process.kill()


def test_remote_checkpoint_probe_binds_digest_and_target(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    from servers import vasp_recovery as recovery

    observed = {
        "CHGCAR": {
            "sha256": "a" * 64,
            "bytes": 10,
            "cell": [10, 0, 0, 0, 10, 0, 0, 0, 15],
            "symbols": ["H"],
            "atom_counts": [1],
            "density_grids": 1,
        }
    }
    calls = []

    probe = {"status": "completed", "exit_code": 0, "stdout": json.dumps(observed)}

    def run(**kwargs):
        calls.append(kwargs)
        return probe.copy()

    monkeypatch.setattr(recovery, "run_remote_process", run)
    snapshot = {
        "transport_receipt": {
            "execution_location": "remote_target",
            "target": "test",
            "observations": [
                {
                    "requested_path": "/root/work",
                    "resolved_path": "/root/work",
                    "path_domain": "remote_posix",
                }
            ],
        },
        "files": [{"name": "CHGCAR", "sha256": "a" * 64, "size": 10}],
    }
    assert not recovery.probe_snapshot_checkpoints(snapshot, "other", "/root/work")
    assert not calls
    assert recovery.probe_snapshot_checkpoints(snapshot, "test", "/root/work") == observed
    for key, value in (("timed_out", True), ("exit_code", 1), ("exit_code", False), ("stdout_truncated", True)):
        before = probe.copy()
        probe[key] = value
        blocked = recovery.probe_snapshot_checkpoints(snapshot, "test", "/root/work")
        assert blocked["CHGCAR"] == {"failure": "checkpoint_probe_failed"}
        probe = before
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "CONTCAR").write_bytes((tmp_path / "POSCAR").read_bytes())
    status = recovery.inspect_checkpoints(
        tmp_path,
        {"CHGCAR": tmp_path / "CHGCAR"},
        True,
        {"CHGCAR": {"checkpoint": observed["CHGCAR"]}},
    )
    assert status["CHGCAR"]["status"] == "header_checks_passed"
    snapshot["files"][0]["sha256"] = "b" * 64
    assert (
        recovery.probe_snapshot_checkpoints(snapshot, "test", "/root/work")["CHGCAR"]["failure"]
        == "checkpoint_changed_since_snapshot"
    )


def test_disk_full_recovery_does_not_offer_damaged_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    from servers.vasp_recovery import vasp_recovery_advice

    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "vasp.err").write_text("No space left on device\n")
    (tmp_path / "CONTCAR").write_text("truncated\n")
    (tmp_path / "WAVECAR").write_bytes(b"short")
    result = vasp_recovery_advice(tmp_path)
    assert result["failure_class"] == "disk_full"
    assert not result["restart_eligible"]
    assert result["recovery_evidence"]["geometry_for_review"] == "POSCAR"
    assert (
        result["recovery_evidence"]["electronic_checkpoints"]["WAVECAR"]["status"] == "do_not_reuse"
    )


def test_vasp_recovery_advice_classifies_restart_artifacts_after_walltime(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "OUTCAR").write_text("wall time exceeded\n", encoding="utf-8")
    (tmp_path / "OSZICAR").write_text(
        " 1 F= -.100000E+01 E0= -.100000E+01 d E =-.1E-04\n", encoding="utf-8"
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "WAVECAR").write_text("wave\n", encoding="utf-8")
    (tmp_path / "vasp.err").write_text("CANCELLED DUE TO TIME LIMIT\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        response = mcp_request(
            process,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "vasp_recovery_advice", "arguments": {"workdir": str(tmp_path)}},
            },
        )
        payload = json.loads(response["result"]["content"][0]["text"])
        assert payload["restart_eligible"] is True
        assert payload["restart_mode"] == "geometry_only"
        assert payload["recovery_evidence"]["electronic_checkpoints"]["WAVECAR"]["status"] == "do_not_reuse"
        assert payload["missing_restart_artifacts"] == ["CHGCAR"]
        assert any("CHGCAR missing" in item for item in payload["recommendations"])
    finally:
        process.kill()


def test_vasp_required_task_family_tools_run_on_fixture(tmp_path: Path) -> None:
    write_minimal_vasp_input_set(tmp_path)
    (tmp_path / "INCAR").write_text(
        "ENCUT=400\nEDIFF=1E-5\nNSW=0\nISMEAR=0\nSIGMA=0.05\nLCHARG=.TRUE.\nLWAVE=.TRUE.\n",
        encoding="utf-8",
    )
    (tmp_path / "runbook.md").write_text(
        "method_profile: static\ntask_family: static\n", encoding="utf-8"
    )
    (tmp_path / "OSZICAR").write_text(
        "DAV: 1 -1.0 -1e-7 2e-8\n"
        " 1 F= -.10000000E+01 E0= -.10000000E+01 d E =-.100000E-05\n",
        encoding="utf-8",
    )
    (tmp_path / "OUTCAR").write_text(
        "Iteration 1( 1)\naborting loop because EDIFF is reached\n"
        "free  energy   TOTEN  =      -1.000000 eV\n"
        "General timing and accounting informations for this job:\n",
        encoding="utf-8",
    )
    (tmp_path / "CONTCAR").write_text(
        (tmp_path / "POSCAR").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "WAVECAR").write_text("wave\n", encoding="utf-8")
    (tmp_path / "CHGCAR").write_text("chg\n", encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        matrix = call_mcp_tool(process, "vasp_task_family_matrix", {}, 1)
        assert matrix["status"] == "ok"
        assert {"static", "neb", "dos_band", "aimd", "phonon", "defect", "hybrid"}.issubset(
            matrix["families"]
        )

        gamma = call_mcp_tool(process, "vasp_kpoints_plan", {"strategy": "gamma"}, 2)
        line = call_mcp_tool(
            process,
            "vasp_kpoints_plan",
            {"strategy": "line", "line_path": ["G 0 0 0", "X 0.5 0 0"]},
            3,
        )
        slab = call_mcp_tool(
            process, "vasp_kpoints_plan", {"strategy": "slab-2d", "mesh": [4, 4, 1]}, 4
        )
        assert gamma["mode"] == "Gamma"
        assert line["mode"] == "Line-mode"
        assert "4 4 1" in slab["content"]

        potcar = call_mcp_tool(
            process,
            "vasp_potcar_verify_order",
            {"poscar_path": str(tmp_path / "POSCAR"), "potcar_path": str(tmp_path / "POTCAR")},
            5,
        )
        assert potcar["status"] == "ok"
        assert potcar["poscar_symbols"] == ["H"]

        compiled = call_mcp_tool(
            process,
            "vasp_input_bundle_compile",
            {
                "project_root": str(tmp_path),
                "workdir": str(tmp_path / "compiled"),
                "task_family": "dos",
                "poscar_path": str(tmp_path / "POSCAR"),
                "potcar_path": str(tmp_path / "POTCAR"),
                "parameter_reasons": {
                    name: f"工具链烟测固定 {name} 为 DOS 模板值, 核对编译与交接行为。"
                    for name in import_vasp_server().INCAR_PROFILE_DEFAULTS["dos"]
                },
                "write": True,
            },
            6,
        )
        assert compiled["status"] == "compiled", compiled
        assert (tmp_path / "compiled" / "INCAR").exists()
        assert (tmp_path / "compiled" / "POSCAR").exists()
        assert (tmp_path / "compiled" / "POTCAR").exists()
        assert "NEDOS" in compiled["files"]["INCAR"]["content"]
        assert compiled["input_summary"]["status"] == "ok"

        accepted = call_mcp_tool(
            process,
            "vasp_acceptance_by_family",
            {
                "workdir": str(tmp_path),
                "task_family": "static",
                **vasp_result_qualification_refs("static-tools"),
            },
            7,
        )
        assert accepted["status"] == "accepted"
        assert accepted["result_qualification"]["status"] == "PASS"
        assert accepted["task_readiness_audit"]["coverage"]["section_count"] == 26
        assert accepted["task_readiness_audit"]["sections"]["static_acceptance"]["status"] in {
            "PASS",
            "WARN",
            "REVIEW",
        }

        route = call_mcp_tool(
            process,
            "vasp_postprocess_route",
            {"workdir": str(tmp_path), "task_family": "dos"},
            8,
        )
        assert "vaspkit_dos_postprocess" in route["required_tools"]
        assert any(step["ready"] is False for step in route["steps"])

        restart = call_mcp_tool(
            process,
            "vasp_restart_plan",
            {
                "workdir": str(tmp_path),
                "task_family": "static",
                "target_workdir": str(tmp_path / "restart"),
            },
            9,
        )
        assert restart["status"] == "ok"
        assert restart["restart_mode"] == "geometry_only"
        assert "CONTCAR" in restart["copy_files"]
        assert not {"WAVECAR", "CHGCAR"}.intersection(restart["copy_files"])
    finally:
        process.kill()


@pytest.mark.parametrize("artifact_kind", ["empty_file", "directory"])
def test_vasp_restart_plan_does_not_offer_unusable_local_checkpoints(
    tmp_path: Path, monkeypatch, artifact_kind: str
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools" / "mcp"))
    vasp = importlib.import_module("servers.vasp")
    write_completed_vasp_task(tmp_path, task_family="relax", logical_task_id="restart")
    for name in ("WAVECAR", "CHGCAR"):
        path = tmp_path / name
        if artifact_kind == "directory":
            path.mkdir()
        else:
            path.touch()

    plan = vasp.vasp_restart_plan({"workdir": str(tmp_path), "task_family": "relax"})

    assert plan["status"] == "ok"
    assert plan["restart_mode"] == "geometry_only"
    assert not {"WAVECAR", "CHGCAR"}.intersection(plan["copy_files"])
    assert plan["missing_restart_artifacts"] == ["WAVECAR", "CHGCAR"]
    assert plan["incar_edits"] == []


@pytest.mark.parametrize(
    ("checkpoints", "restart_mode"),
    [
        ({}, "geometry_only"),
        ({"WAVECAR": "wavefunction\n"}, "wavefunction_only"),
        ({"CHGCAR": "charge\n"}, "charge_density_only"),
        ({"WAVECAR": "wave\n", "CHGCAR": "charge\n"}, "wavefunction_and_charge"),
        ({"WAVECAR": "", "CHGCAR": ""}, "geometry_only"),
    ],
)
def test_vasp_restart_plan_remote_backend_preserves_source_path(
    tmp_path: Path, checkpoints: dict[str, str], restart_mode: str
) -> None:
    workdir = tmp_path / "remote_campaign" / "parent_dual_relax"
    write_completed_vasp_task(workdir, task_family="relax", logical_task_id="parent_dual_relax")
    for name, content in checkpoints.items():
        (workdir / name).write_text(content, encoding="utf-8")
    process = start_mcp_server("vasp")
    try:
        initialize_mcp(process)
        payload = call_mcp_tool(
            process,
            "vasp_restart_plan",
            {
                "backend": "remote",
                "target": "default",
                "workdir": str(workdir),
                "task_family": "relax",
                "remote_fixture_mode": "local_snapshot",
            },
            1,
        )

        assert payload["backend"] == "remote"
        assert payload["workdir"] == str(workdir)
        assert payload["source_workdir"] == str(workdir)
        assert payload["snapshot_workdir"] != payload["source_workdir"]
        assert payload["status"] == "ok"
        assert "CONTCAR" in payload["copy_files"]
        assert payload["restart_mode"] == "geometry_only"
        assert payload["recovery_evidence"]["observed_mode_before_integrity_checks"] == restart_mode
        remote_files = {item["name"]: item for item in payload["remote"]["files"]}
        for name in ("WAVECAR", "CHGCAR"):
            nonempty_source = bool(checkpoints.get(name))
            assert name not in payload["copy_files"]
            assert (name in payload["missing_restart_artifacts"]) is not nonempty_source
            assert not (Path(payload["snapshot_workdir"]) / name).exists()
            assert remote_files[name]["fetched"] is False
            if nonempty_source:
                assert remote_files[name]["size"] == len(checkpoints[name].encode("utf-8"))
                assert len(remote_files[name]["sha256"]) == 64
        if any(checkpoints.values()):
            assert any("compatibility" in item for item in payload["recommendations"])
        assert "D:\\home" not in payload["workdir"]
    finally:
        process.kill()
