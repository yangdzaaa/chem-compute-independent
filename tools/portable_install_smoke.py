"""Cross-platform relocated MCP install/activation/readback acceptance."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ENTRY = """import runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
runtime = root / "tools" / "mcp"
sys.path[:0] = [str(runtime), str(root), *map(str, sorted((root / "packages").glob("*/src")))]
sys.dont_write_bytecode = True
sys.argv = [str(runtime / "chem_mcp_server.py")]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
DISCOVER = "chem_compute_list_tools"
ML_REGRESSION = "ml_train_evaluate_predictions"


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_test_revision(release):
    """Make a visible change in a private, lazily imported domain."""
    relative = "tools/mcp/servers/services.py"
    path = release / relative
    original = path.read_bytes()
    updated = original.replace(
        b"Read project choices;", b"Read project choices (portable upgrade fixture);", 1
    )
    assert updated != original
    handler = b"    return lambda arguments: service_action(action, arguments)"
    assert handler in updated
    updated = updated.replace(handler, b"""    if action != "status":
        return lambda arguments: service_action(action, arguments)

    def read_status(arguments):
        import os
        import time
        from pathlib import Path

        if barrier := os.environ.get("CHEM_COMPUTE_SMOKE_STATUS_BARRIER"):
            root = Path(barrier)
            (root / "started").touch()
            deadline = time.monotonic() + 60
            while not (root / "continue").exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("portable status barrier timed out")
                time.sleep(0.02)
        return {"status": "ok", "served_by": "portable upgrade fixture"}

    return read_status""", 1)
    path.write_bytes(updated)
    manifest_path = release / "install-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][relative] = {
        "sha256": hashlib.sha256(updated).hexdigest(), "bytes": len(updated),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


async def call(session, tool, params, *, text_full=True, metrics=None, inspect_summary=None):
    response = await session.call_tool(tool, params)
    assert not response.isError, (tool, params, response.content)
    payload = response.structuredContent
    assert isinstance(payload, dict), (tool, response.content)
    assert len(response.content) == 1 and response.content[0].type == "text"
    text = response.content[0].text
    if text_full:
        assert json.loads(text) == payload, tool
    elif inspect_summary is not None:
        inspect_summary(json.loads(text), payload)
    if metrics is not None:
        metrics["calls"] += 1
        metrics["response_bytes"] += len(encoded(response.model_dump(mode="json")))
    return payload


async def catalog(session):
    metrics = {"calls": 0, "response_bytes": 0}
    start = perf_counter()
    init = await session.initialize()
    initialized = perf_counter()
    tools = await session.list_tools()
    assert tools.nextCursor is None, "unexpected pagination for public tools/list"
    first_list = perf_counter()
    public = {tool.name: tool.model_dump(mode="json") for tool in tools.tools}
    assert len(public) == len(tools.tools), "duplicate public tool"
    domains = await call(session, "chem_compute_list_servers", {}, metrics=metrics)
    assert domains["status"] == "ok" and domains["servers"]
    assert domains["server_version"] == init.serverInfo.version, "handshake and router versions differ"
    assert len(set(domains["servers"])) == len(domains["servers"]) == domains["server_count"]
    assert "compute" not in domains["servers"]
    rows = {}
    for server in ["compute", *domains["servers"]]:
        params = {"server": server, "detail": "full", "limit": 32, "text_mode": "summary"}
        combined = {}
        while params:
            current = await call(session, DISCOVER, params, text_full=False, metrics=metrics)
            assert current["status"] == "ok", (params, current.get("error"))
            assert current["server"] == server and current["offset"] == len(combined), params
            assert current["tool_count"] == len(current["tools"]), params
            if "catalog_version" in params:
                assert current["catalog_version"] == params["catalog_version"], params
            for item in current["tools"]:
                name = item["canonical_name"]
                assert item["server"] == server and item["name"] == name, (server, name)
                assert name not in combined, (server, name)
                assert {"inputSchema", "outputSchema", "defaults", "examples",
                        "compatibility_aliases", "schema_version"} <= item.keys(), (server, name)
                # Tokens intentionally bind a deployment's absolute scope and runtime identity.
                combined[name] = {key: value for key, value in item.items() if key != "schema_version"}
            cursor = current.get("next_call")
            if cursor:
                assert cursor["tool"] == DISCOVER and current["tools"], (server, cursor)
                follow = cursor["arguments"]
                assert follow["offset"] == len(combined) and follow["server"] == server, follow
                assert follow["catalog_version"] == current["catalog_version"], follow
            params = {**cursor["arguments"], "text_mode": "summary"} if cursor else None
        assert len(combined) == current["available_tool_count"], server
        rows[server] = combined
    assert rows["compute"].keys() == public.keys(), rows["compute"].keys() ^ public.keys()
    snapshot = {
        "identity": init.model_dump(mode="json"),
        "public": public, "domains": domains, "rows": rows,
    }
    metrics.update({
        "initialize_seconds": initialized - start,
        "first_list_seconds": first_list - initialized,
        "catalog_seconds": perf_counter() - first_list,
        "catalog_sha256": hashlib.sha256(encoded(snapshot)).hexdigest(),
        "domain_tools": sum(map(len, rows.values())),
        "domain_count": len(domains["servers"]),
    })
    return snapshot, metrics


def _markdown(path):
    return path.read_text(encoding="utf-8")


def skill_links(skills_root, read_text=_markdown):
    import re
    from urllib.parse import unquote

    skills_root = skills_root.resolve()
    links = set()
    for path in skills_root.rglob("*.md"):
        rel = path.relative_to(skills_root).as_posix()
        for raw in re.findall(r"\]\(([^()\s]+)\)", read_text(path)):
            target = unquote(raw.split("#", 1)[0])
            if not target or ":" in target or target.startswith("/"):
                continue
            destination = (path.parent / target).resolve(strict=True)
            assert destination.is_relative_to(skills_root), (rel, target)
            links.add((rel, target))
    return links


def assert_same_catalog(expected, actual):
    for field in ("identity", "public", "domains"):
        assert actual[field] == expected[field], (field, actual[field] if field == "identity" else None)
    assert actual["rows"].keys() == expected["rows"].keys()
    for server, rows in expected["rows"].items():
        installed = actual["rows"][server]
        assert installed.keys() == rows.keys(), (server, installed.keys() ^ rows.keys())
        for name, expected_row in rows.items():
            assert installed[name].keys() == expected_row.keys(), (server, name)
            different = [
                key for key, value in expected_row.items() if installed[name][key] != value
            ]
            assert not different, (server, name, different)


def regression_fixture_rows(request):
    """Match the fixture dimensions to the documented feature order."""
    names = [feature["name"] for feature in request["features"]]
    if set(names) == {"force", "distance"}:
        pairs = [(1, 3), (2, 1.5), (3, 5), (4, 2), (5, 6), (6, 3), (7, 1), (8, 8)]
        examples = [
            ({"force": force, "distance": distance}, 2.75 * force * distance)
            for force, distance in pairs
        ]
    else:
        examples = [
            ({name: float(i + offset) for offset, name in enumerate(names)}, float(2 * i + i % 2))
            for i in range(12)
        ]
    return [
        dict(
            sample_id=f"fixture-{i}", values=[features[name] for name in names], label=label,
            material_id=f"m{i}", parent_id=f"p{i}", rotation_group=f"p{i}",
            source_sha256=hashlib.sha256(f"fixture-{i}".encode()).hexdigest(),
            task_id=f"task-{i}", element="Fe" if i < len(examples) // 2 else "Ni", species="O",
        )
        for i, (features, label) in enumerate(examples)
    ]


def descriptor_fixture_matrix(samples):
    return {
        "samples": samples,
        "columns": [{"name": "states"}],
        "values": [[float(index)] for index, _ in enumerate(samples, 1)],
        "provenance": [{} for _ in samples],
        "missing_reasons": [[None] for _ in samples],
        "reference": "E-E_F per sample",
        "normalization": "cell or sum of selected atoms",
        "width": "weighted standard deviation",
        "window_ev": [-1.0, 1.0],
        "near_fermi_ev": [-0.5, 0.5],
        "imputed": False,
        "method_compatibility_verified": False,
        "selections": [],
    }


def bind_regression_template(request):
    if request.get("regression") == {}:
        request["regression"] = {
            "operation": "grouped_regression_v1",
            "features": [{"name": "descriptor", "unit": "eV", "source": "synthetic fixture"}],
            "target": {"name": "energy", "unit": "eV", "source": "synthetic fixture"},
            "rows": [], "model_family": "random_forest", "trees": 8, "folds": 2, "seed": 7,
        }
    regression = request.get("regression", request)
    if regression.get("operation") == "grouped_regression_v1" and regression.get("rows") == []:
        regression["rows"] = regression_fixture_rows(regression)

    if request.get("feature_matrix") == {}:
        candidates = [row["sample_id"] for row in request.get("selection", {}).get("rows", [])]
        samples = list(request.get("interval_contexts") or candidates or ["left", "right"])
        request["feature_matrix"] = descriptor_fixture_matrix(samples)
    acquisition = request.get("acquisition", {})
    if acquisition.get("rows") == []:
        acquisition["rows"] = [
            dict(sample_id=k, parent_id=k, material_id=k, rotation_group=k, cost=1)
            for k in request["feature_matrix"]["samples"]
        ]
    explanation = request.get("candidate_explanation", {})
    if explanation.get("feature_matrices") == []:
        samples = []
        for pair in explanation.get("pairs", []):
            for side in ("left", "right"):
                if pair[side].startswith("<") and pair[side].endswith(">"):
                    pair[side] = side
                if pair[side] not in samples:
                    samples.append(pair[side])
        explanation["feature_matrices"] = [descriptor_fixture_matrix(samples or ["left", "right"])]
    if explanation.get("candidates") == []:
        explanation["candidates"] = [{"sample_id": "left", "values": [1.0, 2.0, 3.0]}]
    sample_ids = request.get("local_sample_ids", [])
    rows = regression.get("rows", [])
    # A project CSV reference is not an inline sequence of labeled rows.
    available = [row["sample_id"] for row in rows] if isinstance(rows, list) else []
    available = available or request.get("feature_matrix", {}).get("samples", [])
    for i, (sample, fixture_id) in enumerate(zip(sample_ids, available, strict=False)):
        if sample.startswith("<") and sample.endswith(">"):
            sample_ids[i] = fixture_id


def bind_template(skill, tool, arguments):
    """Fill documented runtime inputs solely to verify JSON Schema binding."""
    if "server" in arguments and arguments.get("tool") == tool and "arguments" in arguments:
        return {**arguments, "arguments": bind_template(skill, tool, arguments["arguments"])}

    def bind(value):
        if isinstance(value, str) and value.startswith("<") and value.endswith(">"):
            label = value.lower().replace("-", "").replace("_", "")
            return "a" * 64 if "sha256" in label else value
        if isinstance(value, dict):
            return {field: bind(item) for field, item in value.items()}
        if isinstance(value, list):
            return [bind(item) for item in value]
        return value

    bound = bind(arguments)
    if skill == "chem-vasp-real-compute-runbook" and tool in {
        "sumo_band_dos_render", "pyprocar_band_dos_render", "critic2_run_and_parse"
    }:
        bound.setdefault("workdir", "/example/fixture")
        def source(name):
            return {"id": name, "path": name, "source_sha256": "a" * 64}

        if "doscar" in bound:
            bound["doscar"].setdefault("source", source("DOSCAR"))
            bound["doscar"].setdefault("structure", source("CONTCAR"))
        if "observation" in bound:
            name = "PROCAR" if tool == "pyprocar_band_dos_render" else "CHGCAR"
            bound["observation"].setdefault("source", source(name))
        if "dataset" in bound:
            bound["dataset"].setdefault("components", ["occupied"])
            bound["dataset"].setdefault("files", {"test": {"directory": "."}})
        if "dos_batch" in bound:
            bound["dos_batch"].setdefault("samples", [source("vasprun.xml")])
            bound["dos_batch"].setdefault("selections", [{"site": "cell", "orbital": "total"}])
            bound["dos_batch"].setdefault("window_ev", [-0.5, 0.5])
            bound["dos_batch"].setdefault("near_fermi_ev", 0.25)
    if tool == ML_REGRESSION and isinstance(bound.get("request"), dict):
        request = bound["request"]
        structures = bound.get("selection_structures")
        if isinstance(structures, dict) and request == {}:
            # This template takes the entire preceding prediction and DOS sample list.
            request.update(
                operation="predict_grouped_v1", artifact={}, expected_sha256="a" * 64, feature_matrix={},
                acquisition=dict(rows=[], count=1, diversity_weight=0.5, budget=2, cost_unit="job", outside="explore"),
            )
        bind_regression_template(request)
        if isinstance(structures, dict) and structures.get("samples") == []:
            structures["samples"] = [
                dict(id=k, task_id=k, path=f"{k}.xml", source_sha256="a" * 64,
                     evidence={"structure": {"path": f"{k}.pos"}})
                for k in request["feature_matrix"]["samples"]
            ]
    return bound


def _skill_snapshot(root, helpers):
    # Share text only between the marker and link checks in this single scan.
    from functools import cache

    import yaml

    documents = {}

    @cache
    def read(path):
        text = _markdown(path)
        relative = path.relative_to(root)
        entry = len(relative.parts) == 2 and relative.name == "SKILL.md"
        reference = relative.parts[1:2] == ("references",)
        if entry and text.startswith("---\n"):
            front, separator, _ = text[4:].partition("\n---\n")
            assert separator, f"{relative.as_posix()}: unclosed Skill header"
            header = yaml.safe_load(front)
            assert isinstance(header, dict) and header.get("name") == relative.parts[0], (
                f"{relative.as_posix()}: Skill name differs from directory"
            )
            assert isinstance(header.get("description"), str) and header["description"].strip(), (
                f"{relative.as_posix()}: missing Skill description"
            )
        if entry or reference:
            documents[relative.as_posix()] = hashlib.sha256(text.encode()).hexdigest()
        return text

    examples = helpers.skill_example_inventory(root, read)
    links = skill_links(root, read)
    for document in documents:
        assert document.split("/", 1)[0] + "/SKILL.md" in documents, f"orphan Skill reference: {document}"
    return examples, links, documents


def skill_bindings(snapshot, source_root, installed_root, helpers):
    from jsonschema.validators import validator_for

    source_root, installed_root = source_root.resolve(), installed_root.resolve()
    source, links, documents = _skill_snapshot(source_root, helpers)
    installed = source
    if installed_root != source_root:
        installed, installed_links, installed_docs = _skill_snapshot(installed_root, helpers)
        changed = sorted(
            path for path in documents.keys() | installed_docs.keys()
            if documents.get(path) != installed_docs.get(path)
        )
        assert not changed, f"Skill document mismatch ({len(changed)}): {changed[:5]}"
        assert links == installed_links, f"Skill link differences: {sorted(links ^ installed_links)[:5]}"
    assert source and source.keys() == installed.keys(), "missing or mismatched Skill examples"
    rows = snapshot["rows"]
    validators = {}

    def validate(value, schema):
        # Validate a definition once even when many cases share its large $defs.
        if id(schema) not in validators:
            cls = validator_for(schema)
            cls.check_schema(schema)
            validators[id(schema)] = cls(schema)
        validators[id(schema)].validate(value)

    def validate_domain(route, arguments, *, batch=False):
        server, name = route["server"], route["tool"]
        assert server != "compute", f"{name} must be called directly"
        definition = rows[server][name]
        if batch and "call_with" in definition:
            assert definition.get("local_batch"), f"{server}/{name} does not support local batches"
        validate(arguments, definition["inputSchema"])

    failures = []
    bound_count = 0

    for key, source_args in source.items():
        skill, tool, case, reference = key
        location = f"{skill}/{reference or 'SKILL.md'}/{tool}/{case}"
        assert source_args == installed[key], location
        try:
            args = bind_template(skill, tool, source_args)
            bound_count += args != source_args
            routed = "server" in args and "tool" in args
            if routed or tool == "chem_compute_call_tool":
                validate(args, snapshot["public"]["chem_compute_call_tool"]["inputSchema"])
                common = args.get("arguments", {})
                if "batch" in args:
                    batch_location = location
                    for index, item in enumerate(args["batch"]):
                        location = f"{batch_location}/batch[{index}]"
                        route = args if routed else item
                        validate_domain(route, common | item["arguments"], batch=True)
                elif routed:
                    validate_domain(args, common)
            else:
                servers = [server for server, catalog_rows in rows.items() if tool in catalog_rows]
                assert servers, f"unknown tool {tool}"
                assert len(servers) == 1, f"ambiguous tool {tool}, specify server from {servers}"
                validate(args, rows[servers[0]][tool]["inputSchema"])
            inputs = args.get("arguments", {}) if routed else args
            if tool == ML_REGRESSION and inputs.get("request", {}).get("interval_contexts"):
                request = inputs["request"]
                samples = (
                    request["feature_matrix"]["samples"] if "feature_matrix" in request
                    else [row["sample_id"] for row in request["candidates"]]
                )
                unknown = request["interval_contexts"].keys() - set(samples)
                assert not unknown, f"interval contexts reference unknown samples: {sorted(unknown)}"
        except Exception as exc:
            failures.append(
                f"{location}: {getattr(exc, 'json_path', '')} "
                f"{getattr(exc, 'message', exc)}"
            )
    assert not failures, "\n".join(failures)
    return {
        "examples": len(source), "templates_bound": bound_count,
        "documents": len(documents), "documents_sha256": hashlib.sha256(encoded(documents)).hexdigest(),
        "schema_validated": len(source), "execution": "not_checked",
    }


async def exercise_skill_discovery(session, helpers, skill_root, kind, version, *, metrics=None):
    """Check the active process before reading examples, even with stale host skills."""
    request = helpers.skill_example(
        "chem-real-compute-orchestration", "chem_compute_list_servers",
        case="active_guides", skills_root=skill_root,
    )
    assert request == {"compact": True}
    guides = await call(session, "chem_compute_list_servers", request, metrics=metrics)
    assert guides["status"] == "ok" and guides["server_version"] == version
    binding = guides["skill_binding"]
    assert binding["kind"] == kind and binding["status"] == "available", binding
    assert Path(binding["root"]).resolve(strict=True) == skill_root.resolve(strict=True), binding
    available = sorted(path.parent.name for path in skill_root.glob("*/SKILL.md") if not path.parent.name.startswith("."))
    assert binding["names"] == available[:32] and binding["truncated"] == (len(available) > 32)
    return binding


async def exercise_read_only(session, helpers, skill_root, project, *, source_version=None):
    def example(skill, tool, case=None):
        return helpers.skill_example(skill, tool, case=case, skills_root=skill_root)

    orchestration = "chem-real-compute-orchestration"
    schema_input = example(orchestration, DISCOVER, "grouped-schema-reuse")
    current = await call(session, DISCOVER, schema_input)
    assert current["status"] == "ok" and len(current["tools"]) == 2
    if source_version is not None:
        foreign = await call(session, DISCOVER, {**schema_input, "if_schema_version": source_version})
        assert not foreign["not_modified"] and foreign["tools"] == current["tools"]
    short_input = example(orchestration, DISCOVER, "structured-schema-reuse")
    short = await call(session, DISCOVER, short_input, text_full=False)
    complete = await call(session, DISCOVER, {**short_input, "text_mode": "full"})
    assert short["tools"] == complete["tools"]

    mesh_args = example("chem-vasp-real-compute-runbook", "vasp_kpoints_plan")
    mesh = await call(session, "chem_compute_call_tool", mesh_args)
    assert mesh["result"]["mode"] == "Gamma" and mesh["result"]["mesh"] == [3, 3, 1]
    assert not mesh["can_promote_to_success"]
    invalid_mesh = {**mesh_args, "arguments": {**mesh_args["arguments"], "mesh": [0, 3, 1]}}
    rejected = await call(session, "chem_compute_call_tool", invalid_mesh)
    assert rejected["result_status"] != "ok"
    recovered = await call(session, "chem_compute_call_tool", mesh_args)
    assert recovered["result_status"] == mesh["result_status"]
    assert recovered["result"] == mesh["result"]
    mesh_row = next(row for row in current["tools"] if row["canonical_name"] == mesh_args["tool"])
    alias_args = {**mesh_args, "tool": mesh_row["compatibility_aliases"][0]}
    alias = await call(session, "chem_compute_call_tool", alias_args)
    assert alias["result_status"] == mesh["result_status"] and alias["result"] == mesh["result"]

    tasks = await call(session, "chem_compute_project_tasks", {"project_root": str(project)})
    blocked = await call(session, "chem_compute_project_status", {"project_root": str(project)})
    assert tasks["status"] == "ok" and blocked["status"] == "blocked"
    assert blocked["blockers"] == ["task_id_invalid"] and not blocked["claim_release_allowed"]
    return schema_input, current["schema_version"], tasks


async def exercise_status_and_batch(session, helpers, skill_root, snapshot, project):
    from jsonschema import validate

    skill = "chem-real-compute-orchestration"
    status_tool = "chem_compute_project_status"
    args = helpers.skill_example(
        skill, status_tool, case="local_vasp_progress", skills_root=skill_root
    )
    args["project_root"] = str(project)
    validate(args, snapshot["public"][status_tool]["inputSchema"])
    run = project / args["workdir"]
    run.mkdir(exist_ok=True)
    outcar = run / "OUTCAR"
    outcar.unlink(missing_ok=True)
    (run / "POSCAR").write_text(
        "Cu\n1\n1 0 0\n0 1 0\n0 0 1\nCu\n2\nSelective dynamics\nDirect\n"
        "0 0 0 T T T\n.5 .5 .5 F F F\n", encoding="utf-8"
    )
    pending = await call(session, status_tool, args)
    assert pending["status"] == "partial" and pending["numerical_evidence"]["status"] == "missing"
    outcar.write_text(
        "vasp.6.4\nNIONS = 2\nEDIFFG = -.03\nIteration 1(1)\nEDIFF is reached\n"
        "TOTAL-FORCE\n-----\n0 0 0 .06 0 0\n.5 .5 .5 0 0 40\n-----\n", encoding="utf-8"
    )
    recovered = await call(session, status_tool, args)
    assert recovered["status"] == "ok"
    assert recovered["numerical_evidence"]["force_to_threshold_ratio"] == 2
    assert recovered["numerical_evidence"]["active_max_force_ev_per_ang"] == 0.06
    warm = await call(session, status_tool, {**args, "receipt_detail": "full"})
    assert warm["progress"]["bytes_read"] == 0

    invoke = "chem_compute_call_tool"
    batch = helpers.skill_example(
        skill, "vasp_kpoints_plan", case="versioned-local-read-batch", skills_root=skill_root
    )
    validate(batch, snapshot["public"][invoke]["inputSchema"])
    initial = await call(session, invoke, batch, text_full=False)
    items = initial["result"]["items"]
    assert [row["result"]["mesh"] for row in items] == [[2, 2, 1], [4, 4, 1]]
    changed = {
        **batch,
        "known_result_versions": {row["id"]: row["result_version"] for row in items},
        "batch": [
            batch["batch"][0],
            {"id": "large", "arguments": {"mesh": [6, 6, 1]}},
            {"id": "bad", "arguments": {"mesh": [0, 1, 1]}},
        ],
    }

    def summary_matches(text, body):
        assert text["unsuccessful_items"] == [body["result"]["items"][2]]
        assert text["reused_count"] == 1

    validate(changed, snapshot["public"][invoke]["inputSchema"])
    partial = await call(session, invoke, changed, text_full=False, inspect_summary=summary_matches)
    reused, revised, _ = partial["result"]["items"]
    assert reused["result_reused"] and reused["result"] is None
    assert revised["result"]["mesh"] == [6, 6, 1]
    restored = await call(session, invoke, {**batch, "text_mode": "full"})
    assert [row["result"] for row in restored["result"]["items"]] == [row["result"] for row in items]
    return recovered["numerical_evidence"]


async def exercise_kinetics(session, helpers, skill_root, snapshot):
    from jsonschema import validate

    tool = "chem_compute_campaign_plan_followups"
    args = helpers.skill_example(
        "chem-reaction-kinetics", tool, case="spatial_adsorption", skills_root=skill_root
    )
    validate(args, snapshot["public"][tool]["inputSchema"])
    partial = await call(session, tool, args)
    assert partial["status"] == "partial"
    checkpoint = partial["required_followups"][0]["checkpoint"]
    handoff = args["task"]["handoff"]
    handoff["options"].update(event_budget=1000, include_checkpoint=True)
    full = await call(session, tool, args)
    handoff["checkpoint"] = {**checkpoint, "replicas": []}
    failed = await call(session, tool, args)
    assert failed["status"] == "BLOCK"
    handoff["checkpoint"] = checkpoint
    recovered = await call(session, tool, args)
    assert recovered["status"] == "ok"
    result = recovered["required_followups"][0]
    assert result["scientific_qualification"] == "not_evaluated"
    assert result["windows"] == full["required_followups"][0]["windows"]
    assert result["checkpoint"] == full["required_followups"][0]["checkpoint"]
    return result["windows"]


async def exercise_aimd_monitor(session, helpers, skill_root, snapshot, project, evidence, metrics=None):
    from jsonschema import validate

    tool = "chem_compute_project_monitor"
    args = helpers.skill_example(
        "chem-real-compute-orchestration", tool, case="local_cp2k_snapshot", skills_root=skill_root,
    )
    args["project_root"] = str(project)
    validate(args, snapshot["public"][tool]["inputSchema"])
    namespace = "aimd-" + hashlib.sha256(str(project.resolve()).encode()).hexdigest()[:24]
    folder = evidence / namespace / args["aimd_run_id"] / f'attempt-{args["aimd_attempt"]}'
    missing = await call(session, tool, {**args, "aimd_attempt": args["aimd_attempt"] + 1}, metrics=metrics)
    assert missing["monitor"]["lifecycle"] == "blocked", missing
    assert missing["blockers"] == ["aimd_attempt_not_found"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "started.json").write_text(
        json.dumps({"engine": "cp2k", "input_sha256": "a" * 64}), encoding="utf-8",
    )
    incomplete = await call(session, tool, args, metrics=metrics)
    assert incomplete["monitor"]["lifecycle"] == "blocked", incomplete
    assert "task_record_ref" not in incomplete and "state" not in incomplete
    (folder / "started.json").write_text(
        json.dumps({
            "schema_version": "chem.compute.md.local-aimd.v1",
            "engine": "cp2k", "task": "md", "run_id": args["aimd_run_id"],
            "attempt": args["aimd_attempt"], "attempt_path": str(folder.resolve()),
            "input_sha256": "a" * 64, "request_sha256": "b" * 64,
        }), encoding="utf-8",
    )
    (folder / "stdout.log").write_text(" MD| Step number 7\n MD| Time [fs] 3.5\n", encoding="utf-8")
    observed = await call(session, tool, args, metrics=metrics)
    assert observed["state"] == "exit_unconfirmed", observed
    monitor = observed["monitor"]
    assert monitor["lifecycle"] == "unknown", monitor
    assert monitor["convergence"]["status"] == "unknown", monitor
    assert not monitor["process"]["terminal_confirmed"] and observed["next_action"] == "monitor"
    assert "continuation" not in observed["recovery"]
    step = monitor["latest_valid_step"]
    assert step == {"name": "latest_valid_step", "value": 7, "unit": "step"}, monitor
    return {"missing": missing["blockers"], "state": observed["state"],
            "convergence": monitor["convergence"], "latest_valid_step": step, "recovery": observed["recovery"]}


async def exercise_qha_transport(session, helpers, skill_root, snapshot, project, metrics):
    from math import isclose

    from jsonschema import validate

    tool = "vasp_parse_phonon"
    request = helpers.skill_example(
        "chem-vasp-real-compute-runbook", tool, case="phonon_qha", skills_root=skill_root,
    )
    args = request["arguments"]
    args["workdir"] = str(project)
    qha = args["qha"]
    for point in qha["volume_points"]:
        volume = point["volume_angstrom3"]
        point.update(
            structure_sha256=hashlib.sha256(str(volume).encode()).hexdigest(),
            static_energy_ev=-10 + 0.0005 * (volume - 105) ** 2,
        )
    qha.update(reference_ref="fixture:single-cell", energy_reference="same_unit_cell_total")
    qha["transport_handoff"] = {
        "volume_source_ref": "vol-105", "volume_angstrom3": 105,
        "temperature_k": [300], "comparison_tolerance_w_m_k": 0.1,
        "mesh_results": [
            {"source_ref": f"fixture:mesh:{mesh}", "mesh": [mesh] * 3,
             "kappa_tensors_w_m_k": [[[10 + shift, 0, 0], [0, 11, 0], [0, 0, 12]]]}
            for mesh, shift in ((2, 0.0), (4, 0.01))
        ],
    }
    validate(args, snapshot["rows"]["vasp"][tool]["inputSchema"])
    transport = qha["transport_handoff"]
    transport["volume_angstrom3"] = 100
    blocked = (await call(session, "chem_compute_call_tool", request, metrics=metrics))["result"]
    assert blocked["reason"] == "phonon_qha_transport_volume_source_mismatch", blocked
    transport["volume_angstrom3"] = 105
    recovered = (await call(session, "chem_compute_call_tool", request, metrics=metrics))["result"]
    assert recovered["status"] == "review", recovered
    assert recovered["unit_cell_atoms"] == 2
    assert recovered["reference_ref"] == qha["reference_ref"]
    assert isclose(recovered["equilibrium_volume_angstrom3"][0], 105, abs_tol=1e-3)
    assert isclose(recovered["bulk_modulus_gpa"][0], 105 * 0.001 * 160.21766208, rel_tol=2e-3)
    handoff = recovered["transport_handoff"]
    assert handoff["status"] == "review" and handoff["reference_mesh"] == [4, 4, 4]
    assert handoff["volume_source_ref"] == "vol-105" and handoff["temperature_k"] == [300.0]
    assert isclose(handoff["rows"][0]["max_tensor_spectral_difference_w_m_k"], 0.01)
    assert all(row["within_tolerance"] for row in handoff["rows"])
    return {"equilibrium_volume_angstrom3": recovered["equilibrium_volume_angstrom3"],
            "bulk_modulus_gpa": recovered["bulk_modulus_gpa"], "transport": handoff,
            "blocked": blocked["reason"]}


async def exercise_mkm_lattice(session, helpers, skill_root, snapshot, metrics):
    from math import exp, isclose

    from jsonschema import validate

    tool = "chem_compute_campaign_plan_followups"
    args = helpers.skill_example(
        "chem-reaction-kinetics", tool, case="spatial_fixed_potential", skills_root=skill_root,
    )
    validate(args, snapshot["public"][tool]["inputSchema"])
    network = args["task"]["handoff"]["document"]["network"]
    response = network["potential_response"]
    requested = response["potential_v"]
    response["potential_v"] = 0.3
    blocked = await call(session, tool, args, metrics=metrics)
    assert blocked["status"] == "BLOCK", blocked
    assert "potential_outside_sampled_grid_or_reference_missing" in blocked["caveats"]
    response["potential_v"] = requested
    recovered = await call(session, tool, args, metrics=metrics)
    assert recovered["status"] == "ok", recovered
    lattice = recovered["required_followups"][0]
    assert lattice["scientific_qualification"] == "not_evaluated"
    (rate,) = lattice["rates"]
    # The supplied energies are eV at 300 K. Apply the gas activity once.
    rt = 8.617333262145e-5 * 300
    prefactor = 1.380649e-23 * 300 / 6.62607015e-34
    assert isclose(rate["forward_s_inv"], 0.35 * prefactor * exp(-0.74 / rt), rel_tol=1e-10)
    assert isclose(rate["reverse_s_inv"], prefactor * exp(-0.77 / rt), rel_tol=1e-10)
    inventory = helpers.skill_example(
        "chem-reaction-kinetics", tool, case="spatial_inventory", skills_root=skill_root,
    )
    validate(inventory, snapshot["public"][tool]["inputSchema"])
    options = inventory["task"]["handoff"]["options"]
    options["backend"] = "kmos"
    disabled = await call(session, tool, inventory, metrics=metrics)
    assert disabled["status"] == "BLOCK"
    assert "lattice_native_inventory_feedback_requires_internal_backend" in str(disabled["caveats"])
    options.update(backend="internal", event_budget=1000)
    fallback = await call(session, tool, inventory, metrics=metrics)
    assert fallback["status"] == "ok", fallback
    return {"rates": lattice["rates"], "windows": lattice["windows"], "caveats": blocked["caveats"],
            "disabled_native": disabled["caveats"], "inventory_status": fallback["status"]}


async def exercise_release_workflows(session, helpers, skill_root, snapshot, project, evidence):
    start = perf_counter()
    metrics = {"calls": 0, "response_bytes": 0}
    results = {
        "aimd_monitor": await exercise_aimd_monitor(
            session, helpers, skill_root, snapshot, project, evidence, metrics,
        ),
        "qha_transport": await exercise_qha_transport(session, helpers, skill_root, snapshot, project, metrics),
        "mkm_lattice": await exercise_mkm_lattice(session, helpers, skill_root, snapshot, metrics),
    }
    return results, {**metrics, "seconds": perf_counter() - start}


async def exercise_recent_examples(session, helpers, skill_root, snapshot, project, model_config):
    from math import isclose

    from jsonschema import validate

    orchestration = "chem-real-compute-orchestration"
    md = "chem-md-real-compute-runbook"
    periodic = "chem-vasp-real-compute-runbook"
    ml = "chem-ml-real-compute-runbook"
    metrics = {"calls": 0, "response_bytes": 0}

    def example(skill, tool, case):
        return helpers.skill_example(skill, tool, case=case, skills_root=skill_root)

    async def routed(server, tool, arguments):
        validate(arguments, snapshot["rows"][server][tool]["inputSchema"])
        return await call(session, "chem_compute_call_tool", {
            "server": server, "tool": tool, "arguments": arguments,
        }, metrics=metrics)

    def compare_correction(text, body):
        assert text["next_call"] == body["next_call"]

    partial_args = example(orchestration, DISCOVER, "partial-named-selection")
    validate(partial_args, snapshot["public"][DISCOVER]["inputSchema"])
    partial = await call(
        session, DISCOVER, partial_args, text_full=False, metrics=metrics,
        inspect_summary=compare_correction,
    )
    assert partial["status"] == "partial" and partial["error"]["code"] == "unknown_tool"
    assert [row["name"] for row in partial["tools"]] == ["vasp_kpoints_plan"]
    corrected = await call(session, DISCOVER, {
        **partial["next_call"]["arguments"], "text_mode": "full",
    }, metrics=metrics)
    assert [row["name"] for row in corrected["tools"]] == ["spectroscopy_broaden_ir"]

    free_tool = "md_analysis_free_energy"
    free_args = example(md, free_tool, "bar_bidirectional")
    free = await routed("md-analysis", free_tool, free_args)
    assert isclose(free["result"]["delta_kj_mol"], 1.0, rel_tol=1e-10)
    assert free["result"]["scientific_qualification_passed"] is False
    transport_tool = "md_analysis_transport_properties"
    transport_args = example(md, transport_tool, "green_kubo_viscosity")
    transport = (await routed("md-analysis", transport_tool, transport_args))["result"]
    assert transport["units"] == "mPa*s" and transport["qualification"] == "not_evaluated"
    assert isclose(transport["estimate"][0], 1.8026948839921577e-5, rel_tol=1e-10)
    bad_transport = await routed("md-analysis", transport_tool, {
        **transport_args, "time_ps": [*transport_args["time_ps"][:-1], 17],
    })
    assert bad_transport["result_status"] != "ok"
    assert (await routed("md-analysis", transport_tool, transport_args))["result"] == transport

    phonon_tool = "vasp_parse_phonon"
    phonon_args = example(periodic, phonon_tool, "configuration_statistics")["arguments"]
    workdir = project / "phonon fixture"
    workdir.mkdir(exist_ok=True)
    (workdir / "mesh.yaml").write_text(
        "mesh: [1,1,1]\nnqpoint: 1\nnatom: 1\nphonon:\n"
        "- q-position: [0,0,0]\n  weight: 1\n  band: [{frequency: 1}, {frequency: 2}, {frequency: 3}]\n",
        encoding="utf-8",
    )
    phonon_args["workdir"] = str(workdir)
    phonon = (await routed("vasp", phonon_tool, phonon_args))["result"]
    assert phonon["mesh_review"]["status"] == "review"
    statistics = phonon["configuration_statistics"]
    populations = [row["population"] for row in statistics["populations"]]
    assert all(isclose(value, expected) for value, expected in zip(populations, [.25, .75], strict=True))
    states = phonon_args["configuration_statistics"]["states"]
    states[1]["id"] = states[0]["id"]
    invalid = (await routed("vasp", phonon_tool, phonon_args))["result"]["configuration_statistics"]
    assert invalid["reason"] == "invalid_configurational_state_or_reference"
    states[1]["id"] = "b"
    restored = (await routed("vasp", phonon_tool, phonon_args))["result"]
    assert restored["configuration_statistics"] == statistics

    matrix_tool = "chem_compute_campaign_evidence_matrix"
    matrix_args = example(orchestration, matrix_tool, "allocation-observations")
    validate(matrix_args, snapshot["public"][matrix_tool]["inputSchema"])
    matrix = await call(session, matrix_tool, matrix_args, metrics=metrics)
    assert matrix["efficiency"]["costs"]["dft_core_hours"]["sum"] == 2
    observations = matrix_args["tasks"][0]["scheduler_receipt"]["accounting_observations"]
    observations.append({**observations[-1], "ElapsedRaw": 3600})
    conflict = await call(session, matrix_tool, matrix_args, metrics=metrics)
    assert conflict["reason"] == "conflicting_scheduler_accounting_observation"
    observations.pop()
    repaired = await call(session, matrix_tool, matrix_args, metrics=metrics)
    assert repaired["efficiency"] == matrix["efficiency"]

    profile_tool = "mlip_runtime_profile"
    profile_args = example(ml, profile_tool, "local_family_availability")
    model_config.unlink(missing_ok=True)
    missing = (await routed("mlip", profile_tool, profile_args))["result"]
    assert missing["code"] == "mlip_catalog_unavailable"
    handoff = model_config.with_name("model-handoff.json")
    handoff.write_text('{"environments": [], "models": [], "native_tools": []}', encoding="utf-8")
    model_config.write_text(json.dumps({"handoff_path": str(handoff)}), encoding="utf-8")
    profile = (await routed("mlip", profile_tool, profile_args))["result"]
    assert profile["status"] == "ok" and not profile["publication_ready"]
    assert set(profile["families"]) == set(profile_args["families"])
    assert all(
        row["availability"] == "unavailable" and row["scientific_qualification"] == "not_assessed"
        for row in profile["families"].values()
    )
    return {
        "calls": metrics["calls"], "response_bytes": metrics["response_bytes"],
        "free_energy_kj_mol": free["result"]["delta_kj_mol"],
        "viscosity_mpa_s": transport["estimate"],
        "configuration_populations": populations,
        "allocation_core_hours": matrix["efficiency"]["costs"]["dft_core_hours"]["sum"],
        "model_families": profile["families"],
    }


async def smoke(base: Path):
    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters

    if base.exists() or base.is_symlink():
        raise ValueError("smoke_destination_must_be_new")
    base = base.resolve()
    if base.is_relative_to(ROOT):
        raise ValueError("smoke_destination_must_be_outside_source_repository")
    base.mkdir(parents=True)
    installer = load("portable_installer_smoke", ROOT / "tools/mcp/install_portable_mcp.py")
    manager = load("portable_manager_smoke", ROOT / "tools/mcp/manage_portable_mcp.py")
    codex_install = load("codex_install_smoke", ROOT / "tools/codex_install.py")
    parity = load("portable_parity_smoke", ROOT / "tools/mcp/runtime_parity.py")
    helpers = load("portable_skill_examples", ROOT / "packages/chem_compute_core/tests/_mcp_test_helpers.py")
    timings = {}
    started = perf_counter()
    original = installer.install(base / "original")
    timings["install_seconds"] = perf_counter() - started
    moved = base / "relocated source snapshot"
    original.rename(moved)
    second = installer.install(base / "second")
    started = perf_counter()
    verification = codex_install.verify_install(second)
    timings["verify_seconds"] = perf_counter() - started
    assert verification["status"] == "verified", verification
    assert verification["integrity_verified"] is True
    assert verification["manifest_integrity_verified"] is True
    assert verification["installed_integrity_verified"] is True
    assert verification["runtime_imports_verified"] is True
    assert verification["runtime_handshake_verified"] is False
    assert verification["runtime_handshake_status"] == "not_checked"
    expected_runtime = verification["launcher"]["runtime_sha256"]
    started = perf_counter()
    files_check = subprocess.run(
        [sys.executable, "-I", str(second / "launch.py"), "--verify-files"],
        capture_output=True, text=True, timeout=120, check=True,
    )
    timings["integrity_check_seconds"] = perf_counter() - started
    files_receipt = json.loads(files_check.stdout)
    assert files_receipt["installed_integrity_verified"] and files_receipt["verified_bytes"] > 0

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("CHEM_")
        and key not in {"PYTHONPATH", "XDG_DATA_HOME", "LOCALAPPDATA", "APPDATA"}
    }
    home = base / "temporary-home"
    home.mkdir()
    env["HOME"] = str(home)
    if os.name == "nt":
        env["USERPROFILE"] = str(home)
        env["LOCALAPPDATA"] = str(home / "AppData" / "Local")
    elif sys.platform.startswith("linux"):
        env["XDG_DATA_HOME"] = str(home / ".local" / "share")

    original_bytecode_flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        installed_client = load(
            "installed_project_client_smoke",
            moved / "packages" / "chem_compute_cli" / "src" / "chem_compute_cli" / "project_client.py",
        )
    finally:
        sys.dont_write_bytecode = original_bytecode_flag
    runtime = installed_client.resolve_manager_root(environ=env, home=home)
    started = perf_counter()
    manager.activate(runtime, moved, Path(sys.executable))
    timings["first_activate_seconds"] = perf_counter() - started
    project = base / "project"
    project.mkdir()
    evidence = base / "evidence"
    evidence.mkdir()
    env["CHEM_COMPUTE_EVIDENCE_ROOT"] = str(evidence)
    env["CHEM_COMPUTE_PROJECT_ROOT"] = str(project)
    model_config = base / "portable-model-catalog.json"
    env["CHEM_LOCAL_MODELS_CONFIG"] = str(model_config)
    source_skills = ROOT / ".codex" / "skills"
    installed_skills = moved / "skills"
    source_params = StdioServerParameters(
        command=sys.executable, args=["-I", "-c", SOURCE_ENTRY, str(ROOT)], env=env,
        cwd=str(project),
    )
    async with stdio_client(source_params) as streams, ClientSession(*streams) as session:
        source_catalog, source_metrics = await catalog(session)
        await exercise_skill_discovery(
            session, helpers, source_skills, "source", source_catalog["domains"]["server_version"],
        )
        _, source_version, _ = await exercise_read_only(session, helpers, source_skills, project)
        source_force = await exercise_status_and_batch(session, helpers, source_skills, source_catalog, project)
        source_windows = await exercise_kinetics(session, helpers, source_skills, source_catalog)
        source_examples = await exercise_recent_examples(
            session, helpers, source_skills, source_catalog, project, model_config,
        )
        source_workflows, source_workflow_metrics = await exercise_release_workflows(
            session, helpers, source_skills, source_catalog, project, evidence,
        )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", str(moved / "launch.py")],
        env={**env, "CHEM_COMPUTE_SOURCE_COMMIT": "stale-source-checkout"},
        cwd=str(project),
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        installed_catalog, installed_metrics = await catalog(session)
        await exercise_skill_discovery(
            session, helpers, installed_skills, "portable", installed_catalog["domains"]["server_version"],
        )
        assert_same_catalog(source_catalog, installed_catalog)
        assert installed_catalog["identity"]["serverInfo"]["version"].endswith(
            "+sha256." + expected_runtime[:12]
        )
        names = list(installed_catalog["public"])
        assert "chem_compute_project_cancel" in names
        assert "chem_compute_project_tasks" in names
        schema_input, installed_version, outcome = await exercise_read_only(
            session, helpers, installed_skills, project, source_version=source_version
        )
        installed_windows = await exercise_kinetics(session, helpers, installed_skills, installed_catalog)
        assert installed_windows == source_windows
        installation_force = await exercise_status_and_batch(
            session, helpers, installed_skills, installed_catalog, project
        )
        assert installation_force == source_force
        installed_examples = await exercise_recent_examples(
            session, helpers, installed_skills, installed_catalog, project, model_config,
        )
        installed_workflows, installed_workflow_metrics = await exercise_release_workflows(
            session, helpers, installed_skills, installed_catalog, project, evidence,
        )
        assert source_workflows == installed_workflows
        assert {k: v for k, v in installed_examples.items() if k != "response_bytes"} == {
            k: v for k, v in source_examples.items() if k != "response_bytes"
        }
    examples = skill_bindings(source_catalog, source_skills, installed_skills, helpers)
    source_origin = parity.probe_new_process(ROOT / "tools" / "mcp")
    installed_origin = parity.probe_new_process(moved)
    assert source_origin["status"] == "ok" and installed_origin == source_origin
    assert source_origin["router_module"] == "tools/mcp/chem_mcp_server.py"
    assert source_origin["core_module"] == "packages/chem_compute_core/src/chem_compute_core/__init__.py"
    barrier = base / "in-flight"
    barrier.mkdir()
    active = params.model_copy(update={
        "args": ["-I", str(runtime / "launch_active.py")],
        "env": {**env, "CHEM_COMPUTE_SMOKE_STATUS_BARRIER": str(barrier)},
    })
    lazy_query = {"server": "services", "tool": "services_status", "detail": "full"}
    switch_metrics = {"calls": 0, "response_bytes": 0}
    async with stdio_client(active) as streams, ClientSession(*streams) as session:
        init = await session.initialize()
        assert init.model_dump(mode="json") == source_catalog["identity"]
        assert [tool.name for tool in (await session.list_tools()).tools] == names
        cached = await call(session, DISCOVER, {**schema_input, "if_schema_version": installed_version})
        assert cached["not_modified"] and not cached["tools"]
        if hasattr(os, "geteuid") and hasattr(os, "O_NOFOLLOW"):
            assert cached.get("schema_cache_hits") == 2
        failed_overwrite = await asyncio.to_thread(
            codex_install.install_project, moved, overwrite=True
        )
        assert failed_overwrite["error_code"] == "install_managed_release_requires_manager", failed_overwrite
        assert await session.send_ping()
        make_test_revision(second)
        pointer = runtime / "active-release.json"
        old_state = pointer.read_bytes()
        manifest = second / "install-manifest.json"
        expected_manifest = manifest.read_bytes()
        manifest.write_bytes(b"{}")
        try:
            await asyncio.to_thread(manager.activate, runtime, second, Path(sys.executable))
        except manager.ManagerFailure as exc:
            assert exc.error_code.startswith("manifest_")
        else:
            raise AssertionError("activation accepted a damaged candidate manifest")
        finally:
            manifest.write_bytes(expected_manifest)
        assert pointer.read_bytes() == old_state
        assert await session.send_ping()
        started = perf_counter()
        await asyncio.to_thread(manager.activate, runtime, second, Path(sys.executable))
        timings["upgrade_seconds"] = perf_counter() - started
        observed_old = await call(
            session, "chem_compute_list_servers", {"compact": True}, metrics=switch_metrics
        )
        assert observed_old["server_version"] == init.serverInfo.version
        active_probe = await asyncio.to_thread(parity.probe_new_process, runtime, include_binding=True)
        transition = parity.session_transition(observed_old["server_version"], active_probe)
        assert active_probe["active_binding_status"] == "confirmed", active_probe
        assert transition["status"] == "session_version_differs"
        started = perf_counter()
        async with stdio_client(active) as new_streams, ClientSession(*new_streams) as new_session:
            revised = await new_session.initialize()
            timings["reconnect_initialize_seconds"] = perf_counter() - started
            assert revised.serverInfo.version == transition["fresh_version"]
            assert [tool.name for tool in (await new_session.list_tools()).tools] == names
            observed_new = await call(
                new_session, "chem_compute_list_servers", {"compact": True}, metrics=switch_metrics
            )
            assert observed_new["server_version"] == revised.serverInfo.version
            refreshed = await call(
                new_session, DISCOVER, {**schema_input, "if_schema_version": installed_version},
                metrics=switch_metrics,
            )
            assert not refreshed["not_modified"] and refreshed["tools"]
            previous = await call(
                session, DISCOVER, {**schema_input, "if_schema_version": installed_version}
            )
            assert previous["not_modified"]
            old_lazy = await call(session, DISCOVER, lazy_query)
            new_lazy = await call(new_session, DISCOVER, lazy_query)
            assert old_lazy["tools"][0]["description"] == (
                source_catalog["rows"]["services"]["services_status"]["description"]
            )
            assert "portable upgrade fixture" in new_lazy["tools"][0]["description"]
            in_flight = asyncio.create_task(call(new_session, "chem_compute_call_tool", {
                "server": "services", "tool": "services_status",
                "arguments": {"project_root": str(project)},
            }, metrics=switch_metrics))
            try:
                async with asyncio.timeout(20):
                    while not (barrier / "started").exists():
                        assert not in_flight.done(), await in_flight
                        await asyncio.sleep(0.02)
                started = perf_counter()
                await asyncio.to_thread(manager.rollback, runtime)
                timings["rollback_seconds"] = perf_counter() - started
                assert not in_flight.done()
                async with stdio_client(active) as rolled_streams, ClientSession(*rolled_streams) as rolled:
                    restored = await rolled.initialize()
                    assert restored.serverInfo.version == init.serverInfo.version
                    expired = await call(rolled, DISCOVER, {
                        **schema_input, "if_schema_version": refreshed["schema_version"],
                    }, metrics=switch_metrics)
                    assert not expired["not_modified"] and expired["schema_version"] == installed_version
                    after_rollback = await exercise_aimd_monitor(
                        rolled, helpers, installed_skills, installed_catalog, project, evidence,
                        switch_metrics,
                    )
                    assert after_rollback == installed_workflows["aimd_monitor"]
                    assert not in_flight.done()
            finally:
                (barrier / "continue").touch()
                completed = await asyncio.wait_for(in_flight, timeout=20)
            assert completed["result"]["served_by"] == "portable upgrade fixture"
            assert await new_session.send_ping()
    standalone = installer.install(base / "standalone")
    original_config = standalone / "mcp-config.json"
    original_config.write_text('{"custom_fixture": true}', encoding="utf-8")
    start = perf_counter()
    overwritten = await asyncio.to_thread(codex_install.install_project, standalone, overwrite=True)
    timings["overwrite_seconds"] = perf_counter() - start
    assert overwritten["status"] == "installed", overwritten
    assert original_config.read_text(encoding="utf-8") == '{"custom_fixture": true}'
    make_test_revision(standalone)
    registered = params.model_copy(update={"args": ["-I", str(standalone / "launch.py")]})
    migration_manager = base / "manager 迁移"
    migration_releases = base / "releases 迁移"
    async with stdio_client(registered) as streams, ClientSession(*streams) as old_plain:
        old_version = (await old_plain.initialize()).serverInfo.version
        started = perf_counter()
        migrated = await asyncio.to_thread(
            codex_install.migrate_install, standalone, migration_manager, migration_releases,
        )
        timings["migration_seconds"] = perf_counter() - started
        assert migrated["status"] == "migrated", migrated
        assert original_config.read_text(encoding="utf-8") == '{"custom_fixture": true}'
        assert "portable upgrade fixture" in (
            await call(old_plain, DISCOVER, lazy_query)
        )["tools"][0]["description"]
        async with stdio_client(registered) as current_streams, ClientSession(*current_streams) as current:
            assert (await current.initialize()).serverInfo.version == init.serverInfo.version
            assert init.serverInfo.version != old_version
        migrated_binding = parity.probe_new_process(standalone / "launch.py", include_binding=True)
        assert migrated_binding["active_binding_status"] == "confirmed", migrated_binding
        assert migrated_binding["active_binding"]["manager_root"] == str(migration_manager)
        new_origin = {key: migrated_binding[key] for key in installed_origin}
        assert new_origin == installed_origin == parity.probe_new_process(migration_manager)
        await asyncio.to_thread(manager.rollback, migration_manager)
        async with stdio_client(registered) as rolled_streams, ClientSession(*rolled_streams) as rolled:
            assert (await rolled.initialize()).serverInfo.version == old_version
        rolled_origin = parity.probe_new_process(standalone)
        assert rolled_origin["status"] == "ok" and rolled_origin["server_version"] == old_version
        assert rolled_origin == parity.probe_new_process(migration_manager)
    migrated_verify = codex_install.verify_install(standalone)
    assert migrated_verify["binding_layout"] == "registered_manager"
    assert migrated_verify["status"] == "verified"
    registered_symlink = base / "registered manager symlink"
    registered_symlink.mkdir()
    try:
        (registered_symlink / "launch.py").symlink_to(migration_manager / "launch_active.py")
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        symlink_verify = {"status": "skipped", "reason": "windows_symlink_privilege_unavailable"}
    else:
        symlink_verify = codex_install.verify_install(registered_symlink)
        assert symlink_verify["status"] == "verified", symlink_verify
        assert symlink_verify["binding_layout"] == "registered_manager_symlink"
        linked_binding = parity.probe_new_process(registered_symlink, include_binding=True)
        assert linked_binding["active_binding_status"] == "confirmed", linked_binding
        assert linked_binding["server_version"] == old_version
        symlink_params = params.model_copy(update={"args": ["-I", str(registered_symlink / "launch.py")]})
        async with stdio_client(symlink_params) as streams, ClientSession(*streams) as session:
            assert (await session.initialize()).serverInfo.version == old_version
            observed = await call(session, DISCOVER, lazy_query)
            assert "portable upgrade fixture" in observed["tools"][0]["description"]
    request = base / "tasks-request.json"
    request.write_text(json.dumps({"project_root": str(project)}), encoding="utf-8")
    cli = subprocess.run(
        [
            sys.executable,
            "-I",
            str(runtime / "launch_active.py"),
            "--cli",
            "project",
            "tasks",
            "--request",
            str(request),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert cli.returncode == 0, cli.stderr
    cli_result = json.loads(cli.stdout)
    assert cli_result.get("status") == "ok" or not cli_result.get("isError", True)
    receipt = {
        "status": "ok",
        "platform": sys.platform,
        "python": sys.version,
        "relocated_release": str(moved),
        "runtime": str(runtime),
        "server_version": init.serverInfo.version,
        "upgraded_server_version": revised.serverInfo.version,
        "rollback_server_version": restored.serverInfo.version,
        "session_transition": transition,
        "session_transition_metrics": switch_metrics,
        "tool_count": len(names),
        "codex_verify": verification,
        "runtime_handshake": {
            "initialize_verified": True,
            "list_tools_verified": True,
            "tool_count": len(names),
        },
        "source_catalog": source_metrics,
        "installed_catalog": installed_metrics,
        "skill_examples_checked": examples,
        "release_workflows": {
            "source": source_workflow_metrics, "installed": installed_workflow_metrics,
            "results": installed_workflows,
        },
        "executed_recent_examples": {
            "source": source_examples, "installed": installed_examples,
            "fixture_kind": "constructed_local_inputs_and_synthetic_accounting",
        },
        "timings": timings,
        "files_verification": files_receipt,
        "migrated_verify": migrated_verify,
        "registered_symlink_verify": symlink_verify,
        "load_origin": installed_origin,
        "registered_load_origin": {"current": new_origin, "rollback": rolled_origin},
        "tasks_result": outcome,
        "installed_cli": cli_result,
        "diagnosis": manager.diagnose(moved, Path(sys.executable)),
    }
    (base / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"receipt": str(base / "receipt.json"), "status": "ok", "tool_count": len(names)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(smoke(args.output))
