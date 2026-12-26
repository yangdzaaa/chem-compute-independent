"""Replay selected existing scientific fixtures through the installed launch command."""

import asyncio
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import pytest

ROOT = Path(__file__).resolve().parents[3]
SOURCE_ENTRY = ROOT / "tools/mcp/chem_mcp_server.py"


def test_source_skill_templates_match_live_catalog(tmp_path):
    import _mcp_test_helpers as helpers
    from mcp.client.stdio import stdio_client
    from tools.portable_install_smoke import SOURCE_ENTRY as source_bootstrap
    from tools.portable_install_smoke import bind_template, catalog, skill_bindings

    from mcp import ClientSession, StdioServerParameters

    skills = ROOT / ".codex" / "skills"
    tool = "ml_train_evaluate_predictions"
    case = "supported-intervals"
    skill = "chem-ml-real-compute-runbook"
    example = helpers.skill_example(skill, tool, case=case, skills_root=skills)
    request = bind_template(skill, tool, example)["request"]
    assert request["feature_matrix"]["samples"] == list(request["interval_contexts"])
    assert example["request"]["feature_matrix"] == {}

    async def verify():
        args = StdioServerParameters(
            command=sys.executable, args=["-I", "-c", source_bootstrap, str(ROOT)],
            cwd=str(tmp_path), env={
                "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
            },
        )
        async with stdio_client(args) as streams, ClientSession(*streams) as session:
            snapshot, _ = await catalog(session)
            assert skill_bindings(snapshot, skills, skills, helpers)["templates_bound"] > 0

    asyncio.run(verify())


def test_skill_batch_checks_each_item_with_shared_arguments(tmp_path):
    import _mcp_test_helpers as helpers
    from tools.portable_install_smoke import skill_bindings

    skill = tmp_path / "sample"
    skill.mkdir()
    snapshot = {
        "public": {"chem_compute_call_tool": {"inputSchema": {}}},
        "rows": {"domain": {"example": {
            "canonical_name": "example",
            "inputSchema": {"required": ["shared", "value"], "properties": {"value": {"type": "number"}}},
        }}},
    }
    args = {
        "server": "domain", "tool": "example", "arguments": {"shared": True},
        "batch": [{"arguments": {"value": 1}}, {"arguments": {"value": 2}}],
    }

    def verify():
        (skill / "SKILL.md").write_text(
            "```json mcp=example\n" + json.dumps(args) + "\n```\n", encoding="utf-8"
        )
        return skill_bindings(snapshot, tmp_path, tmp_path, helpers)

    assert verify()["examples"] == 1
    args["batch"][1]["arguments"]["value"] = "bad"
    with pytest.raises(AssertionError, match="bad"):
        verify()


@pytest.fixture(scope="module")
def portable(tmp_path_factory):
    from tools.mcp.install_portable_mcp import install

    return install(tmp_path_factory.mktemp("portable-science").resolve() / "科研 副本")


def test_scientific_workflows_across_release_switch(tmp_path, record_property):
    import _mcp_test_helpers as helpers
    from jsonschema import validate
    from mcp.client.stdio import stdio_client
    from tools.mcp import install_portable_mcp, manage_portable_mcp
    from tools.portable_install_smoke import (
        ML_REGRESSION,
        call,
        exercise_aimd_monitor,
        exercise_mkm_lattice,
        make_test_revision,
    )
    from tools.portable_install_smoke import SOURCE_ENTRY as source_bootstrap

    from mcp import ClientSession, StdioServerParameters

    pytest.importorskip("sklearn", exc_type=ImportError)
    isotope = "reaction_profile_isotope_rates"
    reader = "visualization_molecular_analysis"
    phonon = "vasp_parse_phonon"
    monitor = "chem_compute_project_monitor"
    campaign = "chem_compute_campaign_plan_followups"
    discovery = {
        "selections": {
            "compute": [monitor, campaign],
            "vasp": [phonon],
            "visualization": [reader],
            "reaction-profile": [isotope],
            "ml-train": [ML_REGRESSION],
        },
        "detail": "full", "text_mode": "summary",
    }
    skills = ROOT / ".codex/skills"
    project, evidence = tmp_path / "project", tmp_path / "evidence"
    project.mkdir()
    evidence.mkdir()
    kappa, cell = _write_qha_transport_files(project)
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(project),
        "CHEM_COMPUTE_EVIDENCE_ROOT": str(evidence),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "",
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    def parameters(args):
        return StdioServerParameters(command=sys.executable, args=args, env=env, cwd=project)

    async def exercise(session, skill_root, started, *, previous_token=None):
        metrics = {"calls": 0, "response_bytes": 0}
        version = (await session.initialize()).serverInfo.version
        initialized = perf_counter()
        domains = await call(session, "chem_compute_list_servers", {"compact": True}, metrics=metrics)
        assert domains["server_version"] == version
        assert set(discovery["selections"]) - {"compute"} <= set(domains["servers"])
        listing = discovery if previous_token is None else {**discovery, "if_schema_version": previous_token}
        definitions = await call(
            session, "chem_compute_list_tools", listing, text_full=False, metrics=metrics,
        )
        discovered = perf_counter()
        assert definitions["status"] == "ok" and not definitions["not_modified"], definitions.get("error")
        rows = {
            row["canonical_name"]: {key: value for key, value in row.items() if key != "schema_version"}
            for row in definitions["tools"]
        }
        assert set(rows) == {reader, isotope, ML_REGRESSION, monitor, campaign, phonon}

        def example(skill, tool, case):
            return helpers.skill_example(skill, tool, case=case, skills_root=skill_root)

        async def invoke(server, tool, arguments):
            validate(arguments, rows[tool]["inputSchema"])
            result = await call(session, "chem_compute_call_tool", {
                "server": server, "tool": tool, "arguments": arguments,
            }, metrics=metrics)
            return result["result"]

        selected = {"public": rows}
        results = {
            "isotope": await _exercise_isotope(project, example, invoke, reader, isotope),
            "multiobjective": await _exercise_multiobjective(project, example, invoke, ML_REGRESSION),
            "qha_transport": await _exercise_equilibrium_transport(project, example, invoke, phonon, kappa, cell),
            "aimd": await exercise_aimd_monitor(session, helpers, skill_root, selected, project, evidence, metrics),
            "kinetics": await exercise_mkm_lattice(session, helpers, skill_root, selected, metrics),
        }
        return (version, definitions["schema_version"], rows, results), {
            **metrics, "initialize_seconds": initialized - started,
            "discovery_seconds": discovered - initialized, "seconds": perf_counter() - started,
        }

    original = install_portable_mcp.install(tmp_path / "original")
    moved = original.rename(tmp_path / "搬迁 副本")
    updated = install_portable_mcp.install(tmp_path / "new version")
    make_test_revision(updated)
    manager = tmp_path / "管理 入口"

    async def compare():
        metrics = {}
        started = perf_counter()
        source_params = parameters(["-I", "-c", source_bootstrap, str(ROOT)])
        async with stdio_client(source_params) as streams, ClientSession(*streams) as session:
            source, metrics["source"] = await exercise(session, skills, started)
        manage_portable_mcp.activate(manager, moved, Path(sys.executable))
        started = perf_counter()
        plain = parameters(["-I", str(moved / "launch.py")])
        active = parameters(["-I", str(manager / "launch_active.py")])
        async with stdio_client(plain) as streams, ClientSession(*streams) as old_session:
            relocated, metrics["relocated"] = await exercise(
                old_session, moved / "skills", started, previous_token=source[1],
            )
            assert relocated[0] == source[0] and relocated[2:] == source[2:]
            manage_portable_mcp.activate(manager, updated, Path(sys.executable))
            started = perf_counter()
            async with stdio_client(active) as upgraded, ClientSession(*upgraded) as session:
                current, metrics["active"] = await exercise(
                    session, updated / "skills", started, previous_token=relocated[1],
                )
                assert current[0] != relocated[0] and current[2:] == source[2:]
                still_cached = await call(old_session, "chem_compute_list_tools", {
                    **discovery, "if_schema_version": relocated[1],
                }, text_full=False)
                assert still_cached["not_modified"] and still_cached["tools"] == []
                manage_portable_mcp.rollback(manager)
                started = perf_counter()
                async with stdio_client(active) as restored, ClientSession(*restored) as resumed:
                    rolled, metrics["rollback"] = await exercise(
                        resumed, moved / "skills", started, previous_token=current[1],
                    )
                    assert rolled == relocated
                assert (await call(session, "chem_compute_list_servers", {"compact": True}))[
                    "server_version"
                ] == current[0]
        return metrics

    for entry, metrics in asyncio.run(compare()).items():
        record_property(entry, json.dumps(metrics))


def _write_qha_transport_files(project):
    h5py = pytest.importorskip("h5py", exc_type=ImportError)
    cell = project / "phono3py.yaml"
    cell.write_text(
        "physical_unit: {length: angstrom}\nprimitive_cell:\n  lattice: [[4, 0, 0], [0, 4, 0], [0, 0, 4]]\n",
        encoding="utf-8",
    )
    data = project / "kappa.hdf5"
    with h5py.File(data, "w") as handle:
        handle["temperature"] = [300, 600]
        handle["mesh"] = [4, 4, 4]
        handle["kappa"] = [[10, 11, 12, 0, 0, 0], [5, 6, 7, 0, 0, 0]]
        handle["kappa_RTA"] = [[9, 10, 11, 0, 0, 0], [4, 5, 6, 0, 0, 0]]
        handle.attrs["chem_compute_primitive_sha256"] = hashlib.sha256(cell.read_bytes()).hexdigest()
    return data, cell


async def _exercise_equilibrium_transport(project, example, invoke, tool, data, cell):
    args = example("chem-vasp-real-compute-runbook", tool, "phonon_qha_equilibrium_transport")["arguments"]
    args["workdir"] = str(project)
    join = args["qha"]["equilibrium_transport"]
    kappa_digest = hashlib.sha256(data.read_bytes()).hexdigest()
    cell_digest = hashlib.sha256(cell.read_bytes()).hexdigest()
    for row in join["sources"]:
        row["phono3py"]["primitive_cell"].update(kappa_sha256=kappa_digest, yaml_sha256=cell_digest)
    join["sources"][1]["temperature_k"] = 450
    partial = await invoke("vasp", tool, args)
    assert partial["status"] == "partial", partial
    good, missing = partial["equilibrium_transport"]
    assert missing["transport"]["reason"] == "phono3py_requested_temperature_missing"
    join["sources"][1]["temperature_k"] = 600
    recovered = await invoke("vasp", tool, args)
    assert recovered["status"] == "review", recovered
    first, second = recovered["equilibrium_transport"]
    assert first == good
    for row, temperature, diagonal in ((first, 300, [10, 11, 12]), (second, 600, [5, 6, 7])):
        transport = row["transport"]
        assert row["temperature_k"] == temperature
        assert row["equilibrium_volume_angstrom3"] == pytest.approx(64, abs=0.01)
        assert transport["status"] == "review" and transport["mesh"] == [4, 4, 4]
        assert transport["lattice_phono3py"]["source"]["source_sha256"] == kappa_digest
        assert transport["lattice_phono3py"]["unit"] == "W/m/K"
        assert transport["tensor_w_m_k"] == [
            [value if i == j else 0 for j in range(3)] for i, value in enumerate(diagonal)
        ]
    return {"accepted": [first, second], "missing": missing["transport"]["reason"]}


async def _exercise_isotope(project, example, invoke, reader, tool):
    from copy import deepcopy
    from math import exp

    from packages.chem_compute_ops.tests.test_molecular_reactions import batch
    from scipy.constants import Boltzmann, Planck, c, physical_constants

    args = batch(project, "gaussian")
    names = ("ts", "reactant", "product", "second", "forward", "reverse")
    logs = {name: (project / f"{name}.out").read_text(encoding="utf-8") for name in names}
    cases = []
    for identifier, mass, saddle_g, frequency in (
        ("light", 1.008, -112.44, 100), ("heavy", 2.014, -112.438, 70)
    ):
        parameters = deepcopy(args["parameters"])
        irc = parameters["species"]["ts"]["conformers"][0]["irc"]
        for name, original in logs.items():
            path = f"{identifier}-{name}.out"
            data = f" AtmWgt= 12.000 15.995 {mass}\n" + original
            if name == "ts":
                data = data.replace("-112.44", str(saddle_g)).replace("Frequencies -- -100", f"Frequencies -- -{frequency}")
            (project / path).write_text(data, encoding="utf-8")
            if name in irc["sources"]:
                irc["sources"][name].update(path=path, expected_sha256=hashlib.sha256(data.encode()).hexdigest())
            if name in parameters["species"]:
                parameters["species"][name]["conformers"][0]["path"] = path
        parameters["species"]["reactant"]["conformers"][1]["path"] = f"{identifier}-second.out"
        for species in parameters["species"].values():
            species["isotope_masses_amu"] = [12.0, 15.995, mass]
        cases.append({"id": identifier, "engine": "gaussian", "parameters": parameters})
    output = await invoke("visualization", reader, {
        "project_root": str(project), "operation": "reaction_free_energies",
        "parameters": {"cases": cases, "workers": 1},
    })
    report = output["result"]
    assert [case["status"] for case in report["runs"]] == ["complete", "complete"], report
    request = example("chem-gaussian-real-compute-runbook", tool, "irc_isotopes_wigner")["arguments"]
    request["molecular"] = report
    blocked = await invoke("reaction-profile", tool, {**request, "wigner_max_imaginary_cm1": 90})
    assert blocked["status"] == "BLOCK"
    assert blocked["comparisons"][0]["reason"] == "wigner_imaginary_frequency_outside_low_order_boundary"
    compared = await invoke("reaction-profile", tool, request)
    assert compared["status"] == "ok", compared
    assert compared["rate_model"] == "wigner" and compared["tunneling_model"] == "wigner_low_order"
    (result,) = compared["comparisons"]
    kt = Boltzmann * result["temperature_k"]
    light_factor, heavy_factor = (1 + (Planck * c * 100 * value / kt)**2 / 24 for value in (100, 70))
    expected = exp(0.002 * physical_constants["Hartree energy"][0] / kt) * light_factor / heavy_factor
    rates = result["rates"][0]
    assert rates["wigner"]["numerator_factor"] == pytest.approx(light_factor)
    assert rates["wigner"]["denominator_factor"] == pytest.approx(heavy_factor)
    for direction in ("forward", "reverse"):
        assert rates[direction]["rate_ratio"] == pytest.approx(expected, rel=1e-8)
        assert rates[direction]["numerator_s_inv"] / rates[direction]["denominator_s_inv"] == pytest.approx(expected)
    return result


async def _exercise_multiobjective(project, example, invoke, tool):
    from copy import deepcopy

    from packages.chem_compute_ml.tests.test_regression_chain import matrix, training

    skill = "chem-ml-real-compute-runbook"
    energy = training()
    energy["target"]["name"] = "energy"
    charge = deepcopy(energy)
    charge["target"] = {"name": "charge_transfer", "unit": "1", "source": "synthetic fixture"}
    for label in charge["labels"]:
        label["label"] = (1 + label["label"]) / 10
    args = example(skill, tool, "multiobjective-fit")
    args.update(project_root=str(project))
    args["request"]["targets"] = [energy, charge]
    fitted = await invoke("ml-train", tool, args)
    assert fitted["status"] == "ok", fitted
    receipt = fitted["receipt"]
    assert receipt["blind_front"]["groups"] == 2
    args = example(skill, tool, "multiobjective-selection")
    args.update(project_root=str(project))
    request = args["request"]
    request.update(
        bundle=receipt["bundle"], expected_bundle_sha256="0" * 64,
        feature_matrix=matrix(10, 3, offset=10), compact=False, cache_policy="use",
    )
    selection = request["selection"]
    selection.pop("front_verification")
    selection["rows"] = [
        dict(sample_id=key, material_id=key, parent_id=key, rotation_group=key, cost=1,
             element="Fe", species="O")
        for key in request["feature_matrix"]["samples"]
    ]
    failed = await invoke("ml-train", tool, args)
    assert "multiobjective_bundle_digest_mismatch" in failed["message"]
    request["expected_bundle_sha256"] = receipt["bundle_sha256"]
    recovered = await invoke("ml-train", tool, args)
    assert recovered["status"] == "ok", recovered
    checked = recovered["receipt"]
    assert checked["cache_status"] == "miss"
    plan = checked["plan"]
    points = {row["sample_id"]: (
        row["predictions"]["energy"]["prediction"],
        -row["predictions"]["charge_transfer"]["prediction"],
    ) for row in checked["candidates"]}
    expected = {
        key for key, point in points.items()
        if not any(other != point and all(a <= b for a, b in zip(other, point, strict=True))
                   for other in points.values())
    }
    assert set(plan["pareto_front_ids"]) == expected and plan["cost"] <= 4
    request.update(expected_plan_sha256=plan["plan_sha256"], page_offset=1, page_size=1)
    warm = (await invoke("ml-train", tool, args))["receipt"]
    assert warm["cache_status"] == "hit" and warm["candidates"] == checked["candidates"][1:2]
    request["cache_policy"] = "refresh"
    replayed = (await invoke("ml-train", tool, args))["receipt"]
    assert replayed["cache_status"] == "refreshed"
    assert replayed["plan"] == plan and replayed["candidates"] == warm["candidates"]
    return {"blind_front": receipt["blind_front"], "plan": plan, "points": points,
            "bundle_sha256": receipt["bundle_sha256"]}


@pytest.mark.parametrize("case", ["optuna-grouped-tuning", "tree-shap", "sissopp-grouped-fit"])
def test_source_and_portable_ml_skill_recovery(portable, tmp_path, case, record_property):
    import _mcp_test_helpers as helpers
    from jsonschema import validate
    from mcp.client.stdio import stdio_client
    from tools.portable_install_smoke import ML_REGRESSION, bind_template, call
    from tools.portable_install_smoke import SOURCE_ENTRY as source_bootstrap

    from mcp import ClientSession, StdioServerParameters

    skill = "chem-ml-real-compute-runbook"
    env = {
        "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
        "CHEM_COMPUTE_TASK_AUTHORITY_DSN": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    if case == "sissopp-grouped-fit":
        for key in ("CHEM_COMPUTE_SISSOPP_EXECUTABLE", "CHEM_COMPUTE_SISSOPP_SHA256"):
            if not os.environ.get(key):
                pytest.skip("configure a native SISSO++ executable and an independently retained digest")
            env[key] = os.environ[key]
    else:
        pytest.importorskip("optuna" if case == "optuna-grouped-tuning" else "shap", exc_type=ImportError)

    async def run(entrypoint, skills_root):
        metrics = {"calls": 0, "response_bytes": 0}
        started = perf_counter()
        args = bind_template(
            skill, ML_REGRESSION,
            helpers.skill_example(skill, ML_REGRESSION, case=case, skills_root=skills_root),
        )
        args["project_root"] = str(tmp_path)
        request = args["request"]
        params = StdioServerParameters(command=sys.executable, args=entrypoint, env=env, cwd=tmp_path)
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            identity = (await session.initialize()).serverInfo.version
            servers = await call(session, "chem_compute_list_servers", {"compact": True}, metrics=metrics)
            assert "ml-train" in servers["servers"] and servers["server_version"] == identity
            schema = (await call(session, "chem_compute_list_tools", {
                "server": "ml-train", "tool": ML_REGRESSION, "detail": "full",
            }, metrics=metrics))["tools"][0]["inputSchema"]

            async def invoke(body):
                arguments = {**args, "request": body}
                validate(arguments, schema)
                result = await call(session, "chem_compute_call_tool", {
                    "server": "ml-train", "tool": ML_REGRESSION, "arguments": arguments,
                }, metrics=metrics)
                return result["result"]

            if case == "optuna-grouped-tuning":
                failed = await invoke({**request, "tuning": {**request["tuning"], "timeout_seconds": 1e-10}})
                assert "tuning_time_budget_exhausted" in failed["blockers"]
                checkpoint = failed["receipt"]
                resumed = await invoke({**request, "export_model": True, "tuning": {
                    **request["tuning"], "resume": checkpoint["tuning_checkpoint"],
                    "expected_resume_sha256": checkpoint["tuning_checkpoint_sha256"],
                }})
                fitted = await invoke({**request, "export_model": True})
                assert fitted["status"] == resumed["status"] == "ok", (fitted, resumed)
                fit = fitted["receipt"]
                assert fit["artifact_sha256"] == resumed["receipt"]["artifact_sha256"]
                assert all(row["outer_labels_used"] is False for row in fit["tuning"])
                result = (fit["artifact_sha256"], fit["metrics"])
            elif case == "tree-shap":
                training = await invoke(request["regression"])
                assert training["status"] == "ok", training
                reference = training["receipt"]
                pinned = {**request, "regression_receipt": reference}
                failed = await invoke({**pinned, "expected_regression_receipt_sha256": "0" * 64})
                assert "regression_receipt_digest_mismatch" in failed["message"]
                digest = hashlib.sha256(json.dumps(reference, sort_keys=True, allow_nan=False).encode())
                recovered = await invoke({
                    **pinned, "expected_regression_receipt_sha256": digest.hexdigest(),
                })
                assert recovered["status"] == "ok", recovered.get("message")
                receipt = recovered["receipt"]
                (local,) = receipt["local"]
                assert local["sample_id"] == request["local_sample_ids"][0]
                assert local["method"] == "tree_shap"
                assert receipt["target"]["unit"] == "eV"
                assert receipt["scope_evidence"]["scientific_qualification"] == "not_assessed"
                assert local["baseline"] + sum(local["contributions"].values()) == pytest.approx(
                    local["prediction"], abs=local["additivity_tolerance"]
                )
                result = local
            else:
                training = await invoke(request)
                assert training["status"] == "ok", training
                fit = training["receipt"]
                assert fit["model_family_version"] == "1.2.6"
                assert fit["metrics"]["mae"] < 1e-10
                replay = {
                    "operation": "predict_grouped_v1", "artifact": fit["artifact"],
                    "features": request["features"],
                    "candidates": [{"sample_id": "held-out", "values": [3.5, 2.5]}],
                }
                failed = await invoke({**replay, "expected_sha256": "0" * 64})
                assert "artifact_digest" in failed["message"]
                recovered = await invoke({**replay, "expected_sha256": fit["artifact_sha256"]})
                assert recovered["status"] == "ok", recovered
                (row,) = recovered["receipt"]["predictions"]
                assert row["sample_id"] == "held-out"
                assert row["prediction"] == pytest.approx(2.75 * 3.5 * 2.5)
                result = (fit["metrics"], row)
        return identity, schema, result, {**metrics, "seconds": perf_counter() - started}

    source = asyncio.run(run(["-I", "-c", source_bootstrap, str(ROOT)], ROOT / ".codex/skills"))
    installed = asyncio.run(run(["-I", str(portable / "launch.py")], portable / "skills"))
    assert source[:3] == installed[:3]
    record_property("source", json.dumps(source[3]))
    record_property("installed", json.dumps(installed[3]))


@pytest.mark.parametrize(
    ("module_name", "test_name", "kwargs"),
    [
        ("md.tests.test_interface_stdio", "test_router", {}),
        (
            "md.tests.test_aimd_mcp",
            "test_aimd_native_sidecar_watermark_resumes_once_across_processes",
            {"engine": "vasp"},
        ),
        (
            "md.tests.test_aimd_mcp",
            "test_aimd_native_sidecar_watermark_resumes_once_across_processes",
            {"engine": "cp2k"},
        ),
        ("md.tests.test_aimd_mcp", "test_aimd_tool_selection_to_mlp_and_project_scope", {}),
        ("ml.tests.test_mlp_workflow", "test_source_stdio_mlp_full_workflow", {}),
    ],
    ids=["md-interface", "aimd-native-replay", "aimd-cp2k-replay", "aimd-mlp-bridge", "mlp-scoring-shards"],
)
def test_installed_scientific_workflows(portable, tmp_path, monkeypatch, module_name, test_name, kwargs):
    import mcp

    # Keep Skill lookup and SDK calls on this fixture's specific release even
    # when the outer regression run is pointed at a different managed install.
    monkeypatch.setenv("CHEM_COMPUTE_TEST_PORTABLE_ROOT", str(portable))
    # Keep the existing fixtures and scientific assertions, changing only the SDK process entry.
    module = importlib.import_module("packages.chem_compute_" + module_name)
    original = mcp.StdioServerParameters
    launches = []

    def installed_parameters(*args, **fields):
        source = fields["args"]
        launch = str(portable / "launch.py")
        if source[:1] == ["-c"]:
            # MLP injects a crash before runpy starts the server. Import the hook
            # from this release only, without writing bytecode into its manifest.
            assert module_name == "ml.tests.test_mlp_workflow" and source[2:] == ["-I", launch]
            bootstrap = (
                "import sys\nfrom pathlib import Path\n"
                "root = Path(sys.argv[1]).parent\n"
                "sys.path[:0] = list(map(str, sorted((root/'packages').glob('*/src'))))\n"
                "import chem_compute_ml\n"
                "assert Path(chem_compute_ml.__file__).resolve().is_relative_to(root)\n"
            )
            fields["args"] = ["-I", "-B", "-c", bootstrap + source[1], launch]
        elif source == ["-I", launch]:
            # The shared router helper already selected this portable release.
            # Preserve its isolated interpreter arguments instead of treating
            # the launch script as a source-tree entrypoint.
            fields["args"] = source
        else:
            assert len(source) == 1 and Path(source[0]).resolve() == SOURCE_ENTRY
            fields["args"] = ["-I", launch]
        fields["cwd"] = str(tmp_path)
        env = fields.get("env") or {}
        fields["env"] = {
            key: value for key, value in env.items()
            if not key.startswith("PYTHON") and key != "CHEM_COMPUTE_REPO_ROOT"
        }
        launches.append(fields["args"])
        return original(*args, **fields)

    monkeypatch.setattr(mcp, "StdioServerParameters", installed_parameters)
    if getattr(module, "StdioServerParameters", None) is original:
        monkeypatch.setattr(module, "StdioServerParameters", installed_parameters)
    if kwargs.get("engine") == "cp2k":
        # The crash-injection worker is started directly by the AIMD fixture.
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, (portable / "packages").glob("*/src"))))
    getattr(module, test_name)(tmp_path, **kwargs)
    assert launches
