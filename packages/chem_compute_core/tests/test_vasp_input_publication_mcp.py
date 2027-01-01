"""Project memory inputs -> local exclusive files; synthetic potentials only."""

from __future__ import annotations

import copy
import importlib
import json
import runpy
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import pytest
from _mcp_router_helpers import load_chem_mcp_server
from test_ml_vasp_preparation_mcp import preparation_case as preparation_case

from chem_compute_vasp import (
    VaspExplicitInputRenderingRequest,
    render_explicit_vasp_input_bundle,
    vasp_explicit_input_receipt_sha256,
)


@pytest.fixture
def publication_case(tmp_path, request):
    helpers = runpy.run_path(
        str(Path(__file__).parents[2] / "chem_compute_vasp/tests/test_explicit_input_rendering.py")
    )
    payload = helpers["explicit_payload"]()
    payload["execution_mode"] = getattr(request, "param", "assist")
    sources = tmp_path / "potentials"
    sources.mkdir()
    parts = []
    paths = []
    for element in payload["potcar_policy"]["element_order"]:
        raw = f"synthetic engineering potential {element}\n".encode()
        path = sources / element
        path.write_bytes(raw)
        paths.append(str(path))
        parts.append(raw)
    payload["potcar_policy"]["content_hashes"] = [
        "sha256:" + sha256(raw).hexdigest() for raw in parts
    ]
    payload["potcar_content_sha256"] = sha256(b"".join(parts)).hexdigest()
    payload["potcar_byte_length"] = sum(map(len, parts))
    receipt = render_explicit_vasp_input_bundle(
        VaspExplicitInputRenderingRequest.model_validate_json(json.dumps(payload))
    )
    return {
        "project_root": str(tmp_path),
        "record_manifest": True,
        "workdir": str(tmp_path / "state-inputs"),
        "receipt": receipt.model_dump(mode="json"),
        "receipt_sha256": vasp_explicit_input_receipt_sha256(receipt),
        "potcar_component_paths": paths,
    }


def call(arguments, mode="assist"):
    return load_chem_mcp_server().chem_compute_call_tool(
        {
            "server": "vasp",
            "tool": "vasp_input_publish",
            "execution_mode": mode,
            "arguments": arguments,
        }
    )


def test_publication_returns_manifest_in_memory_by_default(publication_case):
    publication_case.pop("record_manifest")
    first = call(publication_case)["result"]
    assert first["manifest"]["receipt"] == publication_case["receipt"]
    assert "manifest_path" not in first
    assert not (Path(publication_case["workdir"]) / "input-publication.json").exists()
    assert not call(first["replay_request"])["result"]["side_effects_executed"]


def test_project_receipt_publishes_exact_inputs_and_replays(publication_case):
    first = call(publication_case)
    assert first["result_status"] == "ok", first
    result = first["result"]
    workdir = Path(publication_case["workdir"])
    for item in publication_case["receipt"]["rendered_files"]:
        assert (workdir / item["relative_path"]).read_bytes() == item["content"].encode()
    potcar = b"".join(Path(p).read_bytes() for p in publication_case["potcar_component_paths"])
    assert (workdir / "POTCAR").read_bytes() == potcar
    assert potcar.decode() not in json.dumps(result)
    assert not result["runner_dispatch_permitted"]
    assert result["filesystem_materialized"]
    manifest = json.loads((workdir / "input-publication.json").read_text())
    assert manifest == result["manifest"]
    assert manifest["receipt"] == publication_case["receipt"]
    before = {
        p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in workdir.iterdir()
    }
    again = call(json.loads(json.dumps(result["replay_request"])))
    assert again["result_status"] == "ok", again
    assert again["result"]["manifest"] == manifest
    assert again["result"]["publication"]["written_files"] == []
    assert before == {
        p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in workdir.iterdir()
    }


def test_publication_requires_task_reason_for_every_new_active_assignment(publication_case):
    raw = publication_case["receipt"]["request"]
    raw["parameter_reasons"].pop("ENCUT")
    incomplete = render_explicit_vasp_input_bundle(
        VaspExplicitInputRenderingRequest.model_validate_json(json.dumps(raw))
    )
    publication_case.update(
        receipt=incomplete.model_dump(mode="json"),
        receipt_sha256=vasp_explicit_input_receipt_sha256(incomplete),
    )
    blocked = call(publication_case)
    assert blocked["result_status"] == "blocked", blocked
    assert blocked["result"]["blockers"] == ["missing_incar_parameter_reasons"]
    assert blocked["result"]["missing_incar_parameter_reasons"] == ["ENCUT"]
    assert not blocked["result"]["write_attempted"]
    assert not Path(publication_case["workdir"]).exists()

    publication_case["receipt"]["schema_version"] = "withdrawn.v1"
    assert call(publication_case)["result_status"] == "failed"
    assert not Path(publication_case["workdir"]).exists()


NAMES = [
    "input-publication.json",
    "POSCAR",
    "INCAR",
    "KPOINTS",
    "POTCAR.manifest.json",
    "POTCAR",
]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("kind", ["conflict", "directory", "symlink", "dangling"])
def test_any_existing_conflict_or_link_is_preserved(publication_case, tmp_path, name, kind):
    workdir = Path(publication_case["workdir"])
    workdir.mkdir()
    target = workdir / name
    sentinel = tmp_path / "preserve-sentinel"
    sentinel.write_bytes(b"unrelated content must survive\n")
    if kind == "conflict":
        target.write_bytes(sentinel.read_bytes())
    elif kind == "directory":
        target.mkdir()
    else:
        target.symlink_to(sentinel if kind == "symlink" else tmp_path / "absent")
    before = target.lstat()
    result = call(publication_case)
    assert result["result_status"] != "ok", result
    assert not result["result"]["filesystem_materialized"]
    assert {p.name for p in workdir.iterdir()} == {name}
    assert (target.lstat().st_ino, target.lstat().st_mtime_ns) == (
        before.st_ino,
        before.st_mtime_ns,
    )
    assert sentinel.read_bytes() == b"unrelated content must survive\n"


@pytest.mark.parametrize("position", range(6))
@pytest.mark.parametrize("after_link", [False, True])
def test_interrupted_publication_resumes_without_rewriting(
    publication_case, monkeypatch, position, after_link
):
    load_chem_mcp_server()
    vasp = importlib.import_module("servers.vasp_input_compiler")
    publish = vasp.publish_new_bytes
    count = 0

    def interrupted(path, raw):
        nonlocal count
        selected = count == position
        count += 1
        if selected and not after_link:
            raise OSError("synthetic interruption before link")
        result = publish(path, raw)
        if selected:
            raise OSError("synthetic interruption after link")
        return result

    monkeypatch.setattr(vasp, "publish_new_bytes", interrupted)
    blocked = call(publication_case)
    assert blocked["result_status"] != "ok", blocked
    assert blocked["result"]["write_attempted"]
    assert blocked["result"]["side_effects_executed"] is None
    assert blocked["result"]["side_effects_may_have_occurred"]
    workdir = Path(publication_case["workdir"])
    before = (
        {p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in workdir.iterdir()}
        if workdir.exists()
        else {}
    )
    assert len(before) == position + int(after_link)
    if before:
        assert "input-publication.json" in before
    monkeypatch.setattr(vasp, "publish_new_bytes", publish)
    recovered = call(publication_case)
    assert recovered["result_status"] == "ok", recovered
    assert set(recovered["result"]["publication"]["reused_files"]) == set(before)
    for name, fact in before.items():
        path = workdir / name
        assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == fact


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "content",
        "missing",
        "count",
        "component",
        "combined",
        "size",
        "bound",
        "receipt",
        "geometry",
        "manifest",
        "source_path",
    ],
)
def test_source_or_receipt_drift_blocks_before_writing(publication_case, change, tmp_path):
    arguments = copy.deepcopy(publication_case)
    before = None
    if change == "order":
        arguments["potcar_component_paths"].reverse()
    elif change == "content":
        path = Path(arguments["potcar_component_paths"][0])
        path.write_bytes(b"x" * path.stat().st_size)
    elif change == "missing":
        arguments["potcar_component_paths"][0] = str(tmp_path / "missing")
    elif change == "count":
        arguments["potcar_component_paths"].pop()
    elif change == "receipt":
        arguments["receipt_sha256"] = "0" * 64
    elif change == "geometry":
        arguments["receipt"]["request"]["coordinate_set"]["coordinates"][0][0] += 0.1
    elif change == "manifest":
        arguments["expected_manifest_sha256"] = "0" * 64
    elif change == "source_path":
        first = call(arguments)
        assert first["result_status"] == "ok", first
        arguments = first["result"]["replay_request"]
        before = {p.name: p.read_bytes() for p in Path(arguments["workdir"]).iterdir()}
        alias = tmp_path / "same-content-different-source"
        alias.write_bytes(Path(arguments["potcar_component_paths"][0]).read_bytes())
        arguments["potcar_component_paths"][0] = str(alias)
    else:
        payload = arguments["receipt"]["request"]
        if change == "component":
            payload["potcar_policy"]["content_hashes"][0] = "sha256:" + "0" * 64
        else:
            field = "potcar_content_sha256" if change == "combined" else "potcar_byte_length"
            payload[field] = (
                "0" * 64
                if change == "combined"
                else (129 * 1024 * 1024 if change == "bound" else 1)
            )
        # Keep receipt derivation valid so this reaches the source comparison.
        receipt = render_explicit_vasp_input_bundle(
            VaspExplicitInputRenderingRequest.model_validate_json(json.dumps(payload))
        )
        arguments.update(
            receipt=receipt.model_dump(mode="json"),
            receipt_sha256=vasp_explicit_input_receipt_sha256(receipt),
        )
    result = call(arguments)
    assert result["result_status"] != "ok", result
    assert not result["result"]["write_attempted"]
    if before is None:
        assert not Path(arguments["workdir"]).exists()
    else:
        assert before == {p.name: p.read_bytes() for p in Path(arguments["workdir"]).iterdir()}


@pytest.mark.parametrize(
    "target,kind",
    [
        (target, kind)
        for target in ("source", "last_source", "workdir")
        for kind in ("outside", "parent", "symlink")
    ]
    + [("output", "symlink"), ("project_alias", "symlink")],
)
def test_all_paths_admitted_before_source_reads(
    publication_case, tmp_path, monkeypatch, target, kind
):
    load_chem_mcp_server()
    arguments = copy.deepcopy(publication_case)
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.mkdir()
    if target in {"source", "last_source"}:
        value = outside / "source"
        value.write_bytes(b"external content")
        if kind == "parent":
            value = tmp_path / "potentials" / ".." / "potentials" / "Pt"
        elif kind == "symlink":
            link = tmp_path / "linked-source"
            link.symlink_to(Path(arguments["potcar_component_paths"][0]))
            value = link
        arguments["potcar_component_paths"][0 if target == "source" else -1] = str(value)
    elif target == "project_alias":
        alias = tmp_path.parent / (tmp_path.name + "-alias")
        alias.symlink_to(tmp_path, target_is_directory=True)
        arguments["project_root"] = str(alias)
    elif target == "output":
        workdir = Path(arguments["workdir"])
        workdir.mkdir()
        (workdir / "POTCAR").symlink_to(outside / "unknown")
    elif kind == "outside":
        arguments["workdir"] = str(outside / "destination")
    elif kind == "parent":
        arguments["workdir"] = str(tmp_path / "unused" / ".." / "destination")
    else:
        (tmp_path / "linked-dir").symlink_to(outside, target_is_directory=True)
        arguments["workdir"] = str(tmp_path / "linked-dir" / "destination")
    module = importlib.import_module("servers.vasp_input_publication")
    monkeypatch.setattr(
        module,
        "_potcar_snapshot",
        lambda *a: pytest.fail("source bytes read before all paths admitted"),
    )
    result = call(arguments)
    assert result["result_status"] != "ok", result
    assert not result["result"]["write_attempted"]
    assert not (outside / "destination").exists()


@pytest.mark.parametrize("same", [True, False])
def test_publication_race_never_truncates_winner(publication_case, monkeypatch, same):
    load_chem_mcp_server()
    vasp = importlib.import_module("servers.vasp_input_compiler")
    publish = vasp.publish_new_bytes
    captured = []

    def raced(path, raw):
        if not captured:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw if same else b"preserve concurrent winner")
            captured.append((path, path.read_bytes(), path.stat().st_ino))
        return publish(path, raw)

    monkeypatch.setattr(vasp, "publish_new_bytes", raced)
    result = call(publication_case)
    path, raw, inode = captured[0]
    assert path.read_bytes() == raw and path.stat().st_ino == inode
    assert (result["result_status"] == "ok") is same
    if not same:
        assert {p.name for p in path.parent.iterdir()} == {path.name}


def test_concurrent_same_request_recovers_same_manifest(publication_case):
    load_chem_mcp_server()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: call(publication_case), range(4)))
    assert all(r["result_status"] == "ok" for r in results), results
    assert all(r["result"]["manifest"] == results[0]["result"]["manifest"] for r in results)


@pytest.mark.parametrize("publication_case", ["assist", "reproducible"], indirect=True)
def test_project_modes_and_new_source_process_recovery(publication_case):
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    mode = publication_case["receipt"]["request"]["execution_mode"]
    first = call(publication_case, mode)
    assert first["result_status"] == "ok", first
    saved = json.loads(Path(first["result"]["manifest_path"]).read_text())
    arguments = {key: saved[key] for key in publication_case if key != "record_manifest"}
    arguments["record_manifest"] = True
    arguments["expected_manifest_sha256"] = first["result"]["manifest_sha256"]
    process = start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": publication_case["project_root"],
            "CHEM_COMPUTE_EXECUTION_MODE": mode,
            "CHEM_COMPUTE_AUTHORITY_DB": "",
            "CHEM_COMPUTE_EVIDENCE_ROOT": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": publication_case["project_root"],
        },
    )
    try:
        initialize_mcp(process)
        listing = call_mcp_tool(process, "chem_compute_list_tools", {"server": "vasp", "tool": "vasp_input_publish"}, 2)
        spec = next(t for t in listing["tools"] if t["name"] == "vasp_input_publish")
        assert spec["annotations"]["readOnlyHint"] is False
        recovered = call_mcp_tool(
            process,
            "chem_compute_call_tool",
            {
                "server": "vasp",
                "tool": "vasp_input_publish",
                "execution_mode": mode,
                "arguments": arguments,
            },
            3,
        )
        assert recovered["result_status"] == "ok", recovered
        assert recovered["result"]["manifest"] == saved
        assert recovered["result"]["publication"]["written_files"] == []
    finally:
        process.terminate()
        process.wait(timeout=15)


def test_controlled_and_mode_drift_reject_before_reads(publication_case, monkeypatch):
    load_chem_mcp_server()
    module = importlib.import_module("servers.vasp_input_publication")
    monkeypatch.setattr(module, "_potcar_snapshot", lambda *a: pytest.fail("source read"))
    for mode in ("controlled", "reproducible"):
        result = call(publication_case, mode)
        assert result["result_status"] != "ok", result
        assert not result["result"]["write_attempted"]
    assert not Path(publication_case["workdir"]).exists()


def test_candidate_preparation_publishes_each_state_without_executing(
    publication_case, preparation_case, tmp_path, monkeypatch
):
    from test_ml_vasp_preparation_mcp import prepare

    load_chem_mcp_server()
    vasp = importlib.import_module("mcp_execution_ports")
    for module, names in ((vasp, ["run_remote_process"]), (subprocess, ["Popen", "run"])):
        for name in names:
            monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("execution launched"))
    for identity, original in preparation_case["structure_requests"].items():
        raw = copy.deepcopy(publication_case["receipt"]["request"])
        raw.pop("execution_mode")
        raw["canonical_structure"]["canonical_object_id"] = identity
        raw["coordinate_set"]["source_ref"]["ref_id"] = identity
        raw["render_id"] = original["render_id"]
        preparation_case["structure_requests"][identity] = raw
    queue = Path(preparation_case["queue_database_path"])
    before = queue.read_bytes()
    prepared = prepare(tmp_path, preparation_case)
    assert prepared["result_status"] == "ok", prepared
    for number, item in enumerate(prepared["result"]["preparation"]["structure_inputs"].values()):
        arguments = {
            **publication_case,
            "workdir": str(tmp_path / f"state-{number}"),
            "receipt": item["render_receipt"],
            "receipt_sha256": item["receipt_sha256"],
        }
        published = call(arguments)
        assert published["result_status"] == "ok", published
        saved = published["result"]["manifest"]["receipt"]["request"]
        assert preparation_case["task_id"] in saved["source_refs"]
        assert "candidate.A" in saved["source_refs"]
        assert not published["result"]["runner_dispatch_permitted"]
    assert queue.read_bytes() == before


@pytest.mark.parametrize("change", ["missing_source", "changed_source", "changed_valid_receipt"])
def test_saved_publication_cannot_hide_source_or_request_drift(publication_case, change):
    first = call(publication_case)
    assert first["result_status"] == "ok", first
    arguments = first["result"]["replay_request"]
    workdir = Path(arguments["workdir"])
    before = {
        p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in workdir.iterdir()
    }
    if change == "missing_source":
        arguments["potcar_component_paths"][0] += ".missing"
    elif change == "changed_source":
        source = Path(arguments["potcar_component_paths"][0])
        source.write_bytes(b"x" * source.stat().st_size)
    else:
        raw = arguments["receipt"]["request"]
        raw["incar_tags"]["ENCUT"] += 50
        changed = render_explicit_vasp_input_bundle(
            VaspExplicitInputRenderingRequest.model_validate_json(json.dumps(raw))
        )
        arguments.update(
            receipt=changed.model_dump(mode="json"),
            receipt_sha256=vasp_explicit_input_receipt_sha256(changed),
        )
        # Even a new caller-pinned valid receipt cannot overwrite the old bundle.
        arguments.pop("expected_manifest_sha256")
    result = call(arguments)
    assert result["result_status"] != "ok", result
    assert not result["result"]["filesystem_materialized"]
    assert before == {
        p.name: (p.read_bytes(), p.stat().st_ino, p.stat().st_mtime_ns) for p in workdir.iterdir()
    }


@pytest.mark.parametrize("scope", ["project_root", "relative", "repository"])
def test_destination_scope_cannot_be_widened(publication_case, scope):
    arguments = copy.deepcopy(publication_case)
    if scope == "project_root":
        arguments["workdir"] = arguments["project_root"]
    elif scope == "relative":
        arguments["workdir"] = "state-inputs"
    else:
        arguments["project_root"] = str(Path(__file__).parents[3])
        arguments["workdir"] = str(Path(__file__).parents[3] / "forbidden-inputs")
    result = call(arguments)
    assert result["result_status"] != "ok", result
    assert not result["result"]["write_attempted"]


def test_direct_invalid_schema_cannot_trigger_source_reads(publication_case, monkeypatch):
    import jsonschema
    from chem_compute_core.execution_mode import execution_mode_scope

    load_chem_mcp_server()
    module = importlib.import_module("servers.vasp_input_publication")
    jsonschema.Draft202012Validator.check_schema(module.tools()[0].input_schema)
    monkeypatch.setattr(module, "_potcar_snapshot", lambda *a: pytest.fail("source read"))
    with execution_mode_scope("assist"):
        for field, value in (("overwrite", True), ("write", "yes"), ("execution_mode", "assist")):
            result = module.vasp_input_publish({**publication_case, field: value})
            assert result["status"] == "BLOCK", result
            assert not result["write_attempted"]


def test_spacing_notice_survives_restore_without_revising_receipt(publication_case):
    server = load_chem_mcp_server()
    request = copy.deepcopy(publication_case["receipt"]["request"])
    request.pop("execution_mode")
    request["incar_tags"]["KSPACING"] = .18
    request["parameter_reasons"]["KSPACING"] = "合成测试保留已声明的间距以核对优先级。"

    def invoke(tool, **args):
        response = server.chem_compute_call_tool({
            "server": "vasp", "execution_mode": "assist", "tool": tool, "arguments": args,
        })
        assert response["call_status"] == "ok", response.get("error")
        return response["result"]

    preview = invoke("vasp_input_render", request=request)
    pinned = dict(receipt=preview["render_receipt"], receipt_sha256=preview["receipt_sha256"])
    assert "sampling_review" not in pinned["receipt"]
    restored = invoke("vasp_input_restore", **pinned)
    assert restored["receipt_sha256"] == pinned["receipt_sha256"]
    written = call(publication_case | pinned)["result"]
    replay = call(written["replay_request"])["result"]
    assert written["manifest"]["receipt"] == pinned["receipt"]
    assert written["manifest_sha256"] == replay["manifest_sha256"]
    for result in (preview, restored, written, replay):
        assert "incar_kspacing_ignored_by_kpoints" in result["warnings"]
        assert result["sampling_review"]["mesh"] == [3, 3, 1]
        assert result["sampling_review"]["ignored_incar"] == {"KSPACING": "0.18"}
