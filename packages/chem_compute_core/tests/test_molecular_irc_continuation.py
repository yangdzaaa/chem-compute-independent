"""Use format witnesses and real source MCP to check local continuation files."""

import hashlib
import importlib
from itertools import count
from types import SimpleNamespace

import pytest
from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from chem_compute_ops.molecular_irc_jobs import prepare_irc_jobs
from jsonschema import validate
from packages.chem_compute_ops.tests.test_molecular_reactions import batch
from packages.chem_compute_orca.tests.test_irc_trajectory import OUTPUT, XYZ


@pytest.fixture(scope="module")
def irc(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("irc")
    root = tmp_path / "project"
    root.mkdir()
    server = start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    })
    try:
        initialize_mcp(server)
        assert "visualization" in call_mcp_tool(server, "chem_compute_list_servers", {}, 2)["servers"]
        tool = "visualization_molecular_analysis"
        schema = call_mcp_tool(server, "chem_compute_list_tools", {
            "server": "visualization", "tool": tool, "detail": "input",
        }, 3)["tools"][0]["inputSchema"]
        calls = count(4)

        def run(engine, case, stem, **kwargs):
            skill = "chem-orca" if engine == "orca" else "chem-gaussian-real-compute-runbook"
            request = skill_example(skill, tool, case=case)
            args = request["arguments"]
            args.update(project_root=str(root), output_stem=stem)
            args["parameters"]["prepare"].update(kwargs)
            validate(args, schema)
            return call_mcp_tool(server, "chem_compute_call_tool", request, next(calls))["result"]

        yield root, run
    finally:
        server.stdin.close()
        server.wait(timeout=30)


def test_gaussian_constraint_cannot_be_silently_dropped_from_an_irc_seed(irc):
    root, run = irc
    batch(root, "gaussian")
    log = root / "ts.out"
    original = log.read_text()
    for keyword in ("ModRedundant", "ReadFreeze", "ReadOptimize", "GIC"):
        log.write_text(original.replace("def2-SVP", f"def2-SVP Opt=(TS,CalcFC,{keyword}) Freq"))
        result = run("gaussian", "irc_prepare", "check")
        assert result.get("blockers") == ["gaussian_irc_seed_constraints_require_review"]
        assert not list(root.glob("check-*.gjf"))
    log.write_text(original.replace("def2-SVP", "def2-SVP Opt=(TS,CalcFC,Tight) Freq NoSymm"))
    result = run("gaussian", "irc_prepare", "check", directions=["reverse"])
    job, = result["result"]["jobs"]
    deck = (root / job["input"]["path"]).read_text()
    assert "NoSymm IRC=(CalcFC,Reverse,MaxPoints=30)" in deck
    assert not list(root.glob("check-forward*"))


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_split_frequency_cannot_hide_geometry_constraints(irc, engine):
    root, run = irc
    batch(root, engine)
    freq = root / "ts.out"
    original = freq.read_text()
    if engine == "gaussian":
        marker = "Optimization completed.\nStationary point found.\n"
        opt = original.split(" Frequencies")[0].replace("def2-SVP", "def2-SVP Opt=TS")
        opt += "SCF Done: E(UHF) = -112.5\nNormal termination of Gaussian\n"
        constrained = [opt.replace("Opt=TS", "Opt=(TS,ReadFreeze)")]
    else:
        marker = "THE OPTIMIZATION HAS CONVERGED\n"
        opt = original.split("VIBRATIONAL FREQUENCIES")[0].replace("def2-SVP", "def2-SVP OptTS")
        opt += "FINAL SINGLE POINT ENERGY -112.5\n****ORCA TERMINATED NORMALLY****\n"
        constrained = [opt.replace("OptTS", "OptTS\n" + line) for line in (
            "|  3> %geom\n|  4> Constraints { B 0 1 C } end\n|  5> end",
            "|  3> %geom Constraints { B 0 1 C } end end",
            "Number of active constraints .... 1",
        )]
    freq.write_text(original.replace(marker, "").replace("def2-SVP", "def2-SVP Freq"))
    ref = dict(path="ts-opt.out", max_rmsd_angstrom=0.001)
    path = root / ref["path"]
    stem = engine + "-split"
    for text in constrained:
        path.write_text(text)
        blocked = run(engine, "irc_prepare", stem, optimization=ref)
        assert blocked.get("blockers") == [engine + "_irc_seed_constraints_require_review"]
        assert not list(root.glob(stem + "-*"))
    path.write_text(opt)
    valid = run(engine, "irc_prepare", stem, optimization=ref)["result"]
    assert len(valid["jobs"]) == 2 and not valid["scientifically_qualified"]
    assert valid["source"]["optimization"]["expected_sha256"] == hashlib.sha256(opt.encode()).hexdigest()


def test_orca_counts_reported_constraints_even_without_an_echoed_input_block(irc):
    root, run = irc
    batch(root, "orca")
    log = root / "ts.out"
    original = log.read_text()
    log.write_text("Number of active constraints .... 1\n" + original)
    assert run("orca", "irc_prepare", "active").get("blockers") == ["orca_irc_seed_constraints_require_review"]
    assert not list(root.glob("active-*.inp"))
    log.write_text("Number of active constraints .... 0\n" + original)
    assert len(run("orca", "irc_prepare", "free")["result"]["jobs"]) == 2


def test_orca_displaced_endpoint_requires_valid_last_iteration_and_pinned_trajectory(irc):
    root, run = irc
    log = root / "path-forward.out"
    text = OUTPUT.replace("test_IRC", "path-forward_IRC")
    log.write_text(text)
    xyz = root / "path-forward_IRC_F_trj.xyz"
    xyz.write_text(XYZ.replace("test_IRC", "path-forward_IRC"))
    digest = hashlib.sha256(xyz.read_bytes()).hexdigest()

    def endpoint(revision):
        return run("orca", "irc_trajectory", "minimum", expected_trajectory_sha256=revision)

    assert endpoint("0" * 64).get("blockers") == ["forward_trajectory_revision_mismatch"]
    for old, new in [("0.0003", "NaN"), ("0.0003", "******"), ("-0.002", "1D900"),
                     ("0.0003", "-0.002"), ("0.0003", "0.00_03")]:
        log.write_text(text.replace(old, new))
        assert endpoint(digest).get("blockers") == ["forward_irc_iteration_table_invalid"]
        assert not list(root.glob("minimum*.inp"))
    log.write_text(text.replace("0.0003", "3D-4"))
    valid = xyz.read_text()
    for original, malformed, reason in (
        ("-5.1122341", "-5.112_2341", "forward_trajectory_energy_mismatch"),
        ("He 0 0 2.3", "He 0 0 2.3_0", "forward_invalid_frame"),
    ):
        xyz.write_text(valid.replace(original, malformed))
        assert endpoint(hashlib.sha256(xyz.read_bytes()).hexdigest()).get("blockers") == [reason]
        assert not list(root.glob("minimum*.inp"))
    xyz.write_text(valid)
    result = endpoint(digest)["result"]
    assert not result["scientifically_qualified"]
    assert result["source"]["trajectory"]["sha256"] == digest
    job, = result["jobs"]
    assert job["task_family"] == "opt_freq" and "2.3000000000" in (root / job["input"]["path"]).read_text()
    assert endpoint(digest)["result"]["jobs"][0]["input"]["reused"]
    xyz.write_text(xyz.read_text().replace("2.3\n", "2.4\n"))
    assert endpoint(digest).get("blockers") == ["forward_trajectory_revision_mismatch"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_directional_retry_preserves_other_branch_and_binds_matched_minima(irc, engine):
    root, run = irc
    batch(root, engine)
    reverse = root / "reverse.out"
    original = reverse.read_text()
    reverse.write_text(original.rsplit("\n", 2)[0])
    paths = {role: dict(path=role + ".out", atom_map=[0, 1, 2]) for role in ("forward", "reverse")}
    partial = run(engine, "irc_next", "first", paths=paths)["result"]
    assert partial["status"] == "partial" and len(partial["jobs"]) == 1
    assert partial["jobs"][0]["direction"] == "forward"
    retry = run(engine, "irc_next", "retry", paths=paths, retry_directions=["reverse"])["result"]
    assert {j["direction"]: j["task_family"] for j in retry["jobs"]} == {
        "forward": "opt_freq", "reverse": "irc",
    }
    reverse.write_text(original)
    minima = {role: dict(path=role + ".out", atom_map=[0, 1, 2]) for role in ("reactant", "product")}
    matched = run(engine, "irc_next", "ready", paths=paths, minima=minima)["result"]
    assert matched["status"] == "endpoints_matched" and matched["jobs"] == []
    assert not matched["scientifically_qualified"]
    for name, source in matched["irc"]["sources"].items():
        assert source["expected_sha256"] == hashlib.sha256((root / (name + ".out")).read_bytes()).hexdigest()
    paths["reverse"]["expected_sha256"] = "0" * 64
    stale = run(engine, "irc_next", "stale", paths=paths, minima=minima, retry_directions=["reverse"])["result"]
    assert stale["directions"]["reverse"]["reason"] == "irc_preparation_source_revision_mismatch"
    assert stale["jobs"] == []


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_task_reconciliation_requires_confirmed_failure_and_matching_parent(tmp_path, engine):
    """Replay only project receipts here. Read the engine logs and generate actual input bytes."""
    batch(tmp_path, engine)
    skill = "chem-orca" if engine == "orca" else "chem-gaussian-real-compute-runbook"
    args = skill_example(skill, "visualization_molecular_analysis", case="irc_next")["arguments"]
    args.update(task_id="parent", output_stem="retry")
    settings = args["parameters"]["prepare"]
    settings.update(paths={"forward": {"task_id": "ongoing"}, "reverse": {"task_id": "failed"}},
                    retry_directions=["forward", "reverse"])
    reader = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
    context = dict(engine=engine, workdir=str(tmp_path))
    tasks = {"ongoing": dict(context=context, submission_uncertain=True),
             "failed": dict(context=context, local_process_status="failed")}
    writes = {}

    def source(path):
        data = (tmp_path / path).read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    def output(path, data):
        assert path not in writes
        writes[path] = data
        return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}

    service = SimpleNamespace(
        files=SimpleNamespace(root=tmp_path), read_task=tasks.get, _source=source, _binary=output,
        readers={engine: (reader.VERSION, reader.read_scientific)},
    )
    with pytest.raises(ValueError, match="collected_parent_task_required"):
        prepare_irc_jobs(service, args)
    data, digest = source("ts.out")
    identity = {"sha256": digest, "bytes": len(data) - 1}
    tasks["parent"] = dict(context=context, output_origin="local_import", output_identity={"ts.out": identity})
    with pytest.raises(ValueError, match="parent_output_identity_mismatch"):
        prepare_irc_jobs(service, args)
    identity["bytes"] = len(data)
    waiting = prepare_irc_jobs(service, args)["result"]
    assert waiting["status"] == "awaiting_output" and not waiting["jobs"] and not writes
    tasks["failed"]["local_terminal_confirmed"] = True
    result = prepare_irc_jobs(service, args)["result"]
    job, = result["jobs"]
    assert job["direction"] == "reverse" and result["status"] == "partial"
    assert result["directions"]["forward"]["status"] == "awaiting_output"
    name = job["input"]["path"]
    tasks[job["task_id"]] = dict(context=context, submission_uncertain=True, input_identity={
        name: {"sha256": hashlib.sha256(writes[name]).hexdigest()},
    })
    resumed = prepare_irc_jobs(service, args)["result"]
    assert resumed["status"] == "awaiting_output" and not resumed["jobs"]
    tasks[job["task_id"]]["input_identity"][name]["sha256"] = "0" * 64
    conflict = prepare_irc_jobs(service, args)["result"]
    assert conflict["directions"]["reverse"]["reason"] == "irc_task_id_in_use_choose_new_output_stem"
    assert not conflict["jobs"] and len(writes) == 1


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_next_only_selected_direction_retries_then_seeds_its_endpoint(irc, engine):
    root, run = irc
    batch(root, engine)
    stem = engine + "-only"
    path = root / "reverse.out"
    completed = path.read_text()
    path.write_text(completed.rsplit("\n", 2)[0])
    failed = hashlib.sha256(path.read_bytes()).hexdigest()
    paths = {"reverse": dict(path="reverse.out", expected_sha256=failed)}
    options = dict(paths=paths, directions=["reverse"], retry_directions=["reverse"])
    first = run(engine, "irc_next", stem, **options)["result"]
    (job,) = first["jobs"]
    assert job["direction"] == "reverse" and job["task_family"] == "irc"
    assert first["directions"]["forward"]["deferred"] == "irc"
    assert job["restart_from"] == "transition_state" and job["retry_source"]["sha256"] == failed
    assert job["atom_map"] == [0, 1, 2]
    deck = root / job["input"]["path"]
    assert (
        "Reverse,MaxPoints=30" if engine == "gaussian" else "Direction backward"
    ) in deck.read_text()
    paths["forward"] = dict(path="forward.out", atom_map=[0, 1, 2])
    repeated = run(engine, "irc_next", stem, **options)["result"]
    assert repeated["directions"]["forward"]["deferred"] == "opt_freq"
    assert set(repeated["irc"]["sources"]) == {"forward"}
    (retry,) = repeated["jobs"]
    assert retry["input"]["reused"]
    deck.write_text("reviewed input")
    conflict = run(engine, "irc_next", stem, **options)["result"]
    assert not conflict["jobs"] and deck.read_text() == "reviewed input"
    path.write_text(completed)
    stale = run(engine, "irc_next", stem, **options)["result"]
    assert (
        not stale["jobs"]
        and stale["directions"]["reverse"]["reason"] == "irc_preparation_source_revision_mismatch"
    )
    paths["reverse"].pop("expected_sha256")
    unmapped = run(engine, "irc_next", stem, **options)["result"]
    assert (
        not unmapped["jobs"]
        and unmapped["directions"]["reverse"]["reason"] == "reverse_atom_map_required"
    )
    paths["reverse"]["atom_map"] = [0, 1, 2]
    endpoint = run(engine, "irc_next", stem, **options)["result"]
    (seed,) = endpoint["jobs"]
    assert (seed["direction"], seed["expected_endpoint"], seed["task_family"]) == (
        "reverse",
        "reactant",
        "opt_freq",
    )
    assert (root / seed["input"]["path"]).is_file() and not list(root.glob(stem + "-forward*"))
    options["directions"] = ["forward"]
    assert run(engine, "irc_next", stem, **options)["blockers"] == [
        "irc_retry_outside_selected_directions"
    ]
    options.pop("directions")
    both = run(engine, "irc_next", stem + "-default", **options)["result"]
    assert {j["direction"] for j in both["jobs"]} == {"forward", "reverse"}


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_partial_irc_previews_mapped_minimum_without_assigning_other_side(irc, engine):
    root, run = irc
    batch(root, engine)
    order = [1, 2, 0]
    settings = dict(
        directions=["reverse"],
        parent_atom_map=order,
        irc=dict(
            charge=0,
            multiplicity=2,
            atomnos=[8, 1, 6],
            bond_scale=1.2,
            max_rmsd_angstrom=0.1,
            expected_bonds={"reactant": [[1, 2]], "product": [[0, 1]]},
            expected_assignment={"forward": "product", "reverse": "reactant"},
        ),
        paths={"reverse": dict(path="reverse.out", atom_map=order)},
        minima={"reactant": dict(path="product.out", atom_map=order)},
    )

    def review():
        result = run(engine, "irc_next", engine + "-preview", **settings)["result"]
        assert not result["jobs"] and "reaction_request" not in result
        return result, result["directions"]["reverse"]

    bad, row = review()
    assert row["status"] == "blocked" and row["reason"] == "reactant_expected_connectivity_mismatch"
    assert row["rejected_minimum"]["path"] == "product.out"
    assert row["endpoint_preview"]["optimized_bonds"] == [[0, 1]]
    assert set(bad["irc"]["sources"]) == {"reverse"}
    displaced = root / "displaced.out"
    displaced.write_text((root / "reactant.out").read_text().replace("2.8 0 0", "3.6 0 0"))
    settings["minima"]["reactant"]["path"] = displaced.name
    wrong, row = review()
    assert (
        row["reason"] == "optimized_geometry_does_not_match_irc_endpoint"
        and "reactant" not in wrong["irc"]["sources"]
    )
    assert row["endpoint_preview"]["rmsd_angstrom"] > 0.1 and row["endpoint_preview"][
        "optimized_bonds"
    ] == [[1, 2]]
    settings["minima"]["reactant"]["path"] = "reactant.out"
    partial, row = review()
    assert row["status"] == "endpoint_collected" and partial["status"] == "partial"
    assert "endpoint_check" not in partial and set(partial["irc"]["sources"]) == {
        "reverse",
        "reactant",
    }
    pair = row["endpoint_preview"]
    assert (
        pair["status"] == "geometry_and_expected_bonds_consistent"
        and pair["scope"] == "one_branch_not_an_assignment"
    )
    assert (
        pair["terminal_angstrom"]
        == pair["optimized_angstrom"]
        == [[2.8, 0, 0], [1.08, 0, 0], [0, 0, 0]]
    )
    assert pair["rmsd_angstrom"] == pytest.approx(0)
    settings["paths"]["forward"] = dict(path="forward.out", atom_map=order)
    settings["minima"]["product"] = dict(path="product.out", atom_map=order)
    complete, _ = review()
    assert (
        complete["status"] == "endpoints_matched"
        and complete["endpoint_check"]["assignment"] == settings["irc"]["expected_assignment"]
    )


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_interrupted_irc_retry_checks_printed_origin_before_preparing_a_fresh_branch(irc, engine):
    root, run = irc
    batch(root, engine)
    forward = (root / "forward.out").read_text()
    reverse = (root / "reverse.out").read_text().rsplit("\n", 2)[0]
    for index, (text, reason) in enumerate((
        (forward.rsplit("\n", 2)[0], "reverse_retry_direction_mismatch"),
        (reverse.replace("def2-SVP", "def2-TZVP"), "method_or_basis_not_confirmed"),
        (reverse.replace("1.4 ", "2.2 "), "reverse_origin_mismatch"),
        (reverse, None),
    )):
        path = root / f"archive-{engine}-{index}.out"
        path.write_text(text)
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        paths = {"forward": dict(path="forward.out", atom_map=[0, 1, 2]),
                 "reverse": dict(path=path.name, atom_map=[0, 1, 2], expected_sha256=pin)}
        opts = dict(paths=paths, minima={"product": dict(path="product.out", atom_map=[0, 1, 2])},
                    directions=["reverse"], retry_directions=["reverse"])
        stem = f"branch-{engine}-{index}"
        result = run(engine, "irc_next", stem, **opts)["result"]
        assert result["directions"]["forward"]["status"] == "endpoint_collected"
        assert "reaction_request" not in result and not result["scientifically_qualified"]
        if reason:
            assert result["directions"]["reverse"]["retry_blocker"] == reason
            assert not result["jobs"] and not list(root.glob(stem + "-*"))
        else:
            job, = result["jobs"]
            assert job["restart_from"] == "transition_state" and job["retry_source"]["origin_rmsd_angstrom"] == 0
            assert job["retry_source"]["sha256"] == pin and job["direction"] == "reverse"
            prior = root / (stem + "-held-reverse.log")
            prior.write_text("occupied")
            held = run(engine, "irc_next", stem + "-held", **opts)["result"]
            assert not held["jobs"] and held["directions"]["reverse"]["path"] == prior.name
            assert prior.read_text() == "occupied"
        assert path.read_text() == text and (root / "forward.out").read_text() == forward
