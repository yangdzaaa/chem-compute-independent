import hashlib

import pytest
from chem_compute_md.project_engine import MdProjectEngine

DECK = """units real
atom_style atomic
boundary p p p
read_data input.data
pair_style lj/cut 8
pair_coeff 1 1 .01 3.4
minimize 0 1e-8 100 200
reset_timestep 0
fix thermostat all nvt temp 300 300 100
timestep 1
dump frames all custom 10 trace.lammpstrj id type x y z
dump_modify frames sort id
thermo 10
run 100
write_restart final.restart
"""
DATA = """Argon fixture

2 atoms
1 atom types

0 20 xlo xhi
0 20 ylo yhi
0 20 zlo zhi

Masses

1 39.95

Atoms # atomic

1 1 1 1 1
2 1 6 6 6
"""


def test_project_route_reuses_prepared_contract(tmp_path):
    path = tmp_path / "input.in"
    path.write_text(DECK)
    data = tmp_path / "input.data"
    data.write_text(DATA)
    args = {
        "parameters": {"lammps_protocol": {}},
        "project_root": str(tmp_path),
        "input_file": "input.in",
        "input_paths": ["input.data"],
        "backend": "remote",
        "resources": {
            "nodes": 1,
            "ntasks": 1,
            "partition": "64cores",
            "exclusive": True,
            "walltime": "00:05:00",
            "mem": "1G",
        },
    }

    class Runtime:
        def prepare(self, arguments, sources, check):
            assert set(sources) == {"input.in", "input.data"}
            return check({k: v.read_bytes() for k, v in sources.items()}, arguments)

        def submit(self, arguments, script, outputs):
            assert script.count("#SBATCH --exclusive\n") == 1
            assert "srun 'lmp' -in 'input.in' -log log.lammps" in script
            assert outputs == ["log.lammps", "final.restart", "trace.lammpstrj", "stdout", "stderr"]
            return {"status": "planned", "submit_executed": False}

        def analyze(self, arguments, parser):
            return parser(tmp_path, arguments)

    engine = MdProjectEngine(Runtime())
    checked = engine.call("prepare", args)
    assert checked["can_submit"]
    assert checked["lammps_observations"]["input_data"]["atoms"] == 2
    assert checked["lammps_observations"]["input_data"]["net_charge_e"] is None
    data.write_text(DATA.replace("2 1 6 6 6", "1 1 6 6 6"))
    assert "duplicate atom IDs" in engine.call("prepare", args)["blockers"][0]
    data.write_text(DATA)
    assert checked["lammps_observations"]["last_step"] == 100
    assert checked["lammps_observations"]["native"] == dict(
        engine="lammps_real", dt=1.0, step_interval=10, first_step=0
    )
    plan = {"engine_adapter_version": checked["engine_adapter_version"], "check": checked}
    shared = args | dict(_project_preparation_plan=plan, resources=args["resources"] | {"exclusive": False})
    assert engine.call("submit", shared)["blockers"] == ["submission_script_changed_check_stale"]
    assert engine.call("submit", args | dict(_project_preparation_plan=plan))["status"] == "planned"
    edited = args | dict(_project_preparation_plan=plan, module="LAMMPS/other")
    assert engine.call("submit", edited)["blockers"] == ["submission_script_changed_check_stale"]
    (tmp_path / "log.lammps").write_text(
        "units real\nPer MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\n"
        "Step Temp\n0 298\n100 302\nLoop time of 1 on 1 procs for 100 steps with 2 atoms\n"
    )
    analyzed = engine.call("analyze", args | dict(_project_preparation_plan=plan))
    assert analyzed["runs"][0]["converted"]["mean"] == 300
    assert analyzed["expected_last_step"] == 100


@pytest.mark.parametrize(
    "deck,first,last",
    [
        (DECK, 0, 100),
        (
            DECK.replace("read_data input.data", "read_restart previous.restart").replace(
                "minimize 0 1e-8 100 200\nreset_timestep 0\n", ""
            ),
            100,
            200,
        ),
    ],
)
def test_lammps_step_axis(deck, first, last):
    from chem_compute_md.lammps_project import inspect_deck

    result = inspect_deck(deck, ["input.data", "previous.restart"], first)
    assert result["last_step"] == last
    assert result["deck_sha256"] == hashlib.sha256(deck.encode()).hexdigest()
    assert result["native"]["first_step"] == first
    with pytest.raises(ValueError, match="dependency"):
        inspect_deck(deck, [], first)
    with pytest.raises(ValueError, match="overlap"):
        inspect_deck(deck, ["input.data", "previous.restart", "final.restart"], first)


def test_lammps_source_stdio(tmp_path):
    import asyncio
    import os
    import sys
    from pathlib import Path

    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import skill_example

    from mcp import ClientSession, StdioServerParameters

    root = Path(__file__).resolve().parents[3]

    async def invoke():
        server = StdioServerParameters(
            command=sys.executable,
            args=[str(root / "tools/mcp/chem_mcp_server.py")],
            env={
                "PYTHONPATH": os.pathsep.join(map(str, (root / "packages").glob("*/src"))),
                "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path),
                "CHEM_REMOTE_SSH_TARGET": "md-fixture",
            },
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            name = "md_engine_gromacs_run"
            request = skill_example("chem-md-real-compute-runbook", name, case="exclusive_tpr")
            reply = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-engine", tool=name, arguments=request),
            )
            planned = reply.structuredContent["result"]
            assert planned["status"] == "planned" and not planned["submission_performed"]
            assert planned["plan"]["resources"]["exclusive"] is True
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", detail="full", tool="md_engine_lammps_protocol_preview"),
            )
            assert schema.structuredContent["tool_count"] == 1
            result = await session.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-engine",
                    tool="md_engine_lammps_protocol_preview",
                    arguments={"deck": DECK, "input_names": ["input.in", "input.data"]},
                ),
            )
            assert result.structuredContent["result"]["protocol"]["last_step"] == 100
            preview = skill_example(
                "chem-md-real-compute-runbook",
                "md_engine_lammps_protocol_preview",
                case="charged_data",
            )

            async def checked(arguments):
                reply = await session.call_tool(
                    "chem_compute_call_tool",
                    dict(
                        server="md-engine",
                        tool="md_engine_lammps_protocol_preview",
                        arguments=arguments,
                    ),
                )
                return reply.structuredContent["result"]

            bad = await checked(
                preview
                | dict(deck=preview["deck"].replace("atom_style charge", "atom_style atomic"))
            )
            assert bad["status"] == "BLOCK" and "requires per-atom charges" in bad["diagnostic"]
            no_mesh = await checked(
                preview | dict(deck=preview["deck"].replace("kspace_style pppm 1e-4", ""))
            )
            assert no_mesh["status"] == "BLOCK" and "requires kspace_style" in no_mesh["diagnostic"]
            truncated = await checked(
                preview | dict(data_text=preview["data_text"].replace("2 atoms", "30 atoms"))
            )
            assert truncated["status"] == "BLOCK" and "truncated" in truncated["diagnostic"]
            report = (await checked(preview))["protocol"]
            assert report["input_data"]["status"] == "parsed"
            assert report["input_data"]["net_charge_e"] == 0
            assert report["input_data"]["declared_atom_types"] == 2
            assert report["input_data"]["cell_nm"][2] == [0, 0, 2]
            assert report["native"]["engine"] == "lammps_real"
            assert report["state_outputs"]["final.restart"] == dict(
                step=100, command="write_restart"
            )
            deck = preview["deck"]
            missing_integrator = deck.replace(
                "fix integrate all nve", "fix t all langevin 300 300 100 37"
            )
            blocked = await checked(preview | dict(deck=missing_integrator))
            assert blocked["status"] == "BLOCK" and "integration fix" in blocked["diagnostic"]
            duplicate = deck.replace("timestep 1", "fix nvt all nvt temp 300 300 100\ntimestep 1")
            blocked = await checked(preview | dict(deck=duplicate))
            assert blocked["status"] == "BLOCK" and "groups overlap" in blocked["diagnostic"]
            incomplete = deck.replace(
                "run 100\nwrite_restart final.restart", "write_restart final.restart\nrun 100"
            )
            blocked = await checked(preview | dict(deck=incomplete))
            assert blocked["status"] == "BLOCK" and "final step" in blocked["diagnostic"]
            switched = deck.replace(
                "run 100", "run 40\nunfix integrate\nfix integrate all nvt temp 300 300 100\nrun 60"
            )
            resolved = (await checked(preview | dict(deck=switched)))["protocol"]
            assert [
                (r["end_step"], r["integrators"][0]["style"]) for r in resolved["dynamics_stages"]
            ] == [(40, "nve"), (100, "nvt")]
            assert resolved["state_outputs"]["final.restart"]["step"] == 100
            schema = await session.call_tool(
                "chem_compute_list_tools",
                dict(server="md-engine", detail="full", tool="md_engine_lammps_run"),
            )
            assert (
                "reconcile"
                in schema.structuredContent["tools"][0]["inputSchema"]["properties"]["operation"][
                    "enum"
                ]
            )
            args = dict(
                operation="submit",
                remote_root=str(tmp_path),
                remote_workdir=str(tmp_path / "validation"),
                input_file="input.in",
                deck=DECK,
                expected_input_identity={
                    "input.in": {"sha256": hashlib.sha256(DECK.encode()).hexdigest()},
                    "input.data": {"sha256": "e" * 64},
                },
            )
            reply = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-engine", tool="md_engine_lammps_run", arguments=args),
            )
            assert reply.structuredContent["result"]["plan"]["lammps"]["last_step"] == 100
            args["execute"] = True
            denied = await session.call_tool(
                "chem_compute_call_tool",
                dict(server="md-engine", tool="md_engine_lammps_run", arguments=args),
            )
            assert denied.structuredContent["result"]["blockers"] == [
                "lammps_project_lease_or_ticket_required"
            ]

    asyncio.run(invoke())


def test_dedicated_lammps_binds_hash_and_renders_script(tmp_path):
    from chem_compute_md.gromacs_commands import _gromacs_submit_command
    from chem_compute_md.gromacs_request_plan import lammps_run_plan

    args = dict(
        operation="submit",
        remote_root=str(tmp_path),
        remote_workdir=str(tmp_path / "run"),
        input_file="input.in",
        deck=DECK,
        expected_input_identity={
            "input.in": {"sha256": hashlib.sha256(DECK.encode()).hexdigest()},
            "input.data": {"sha256": "a" * 64},
        },
    )
    plan, blockers = lammps_run_plan(args, run_id="test")
    assert not blockers
    assert "#SBATCH --exclusive" not in _gromacs_submit_command(plan)
    plan, blockers = lammps_run_plan(args | {"resources": {"exclusive": True}}, run_id="test")
    assert not blockers
    command = _gromacs_submit_command(plan)
    assert command.count("#SBATCH --exclusive") == 1
    assert ".chem-compute-lammps-md.submit" in command
    assert "srun --ntasks=1" in command
    assert "PIPELINE_INPUT_CHANGED" in command
    args["deck"] += "# source changed\n"
    assert "lammps_invalid_staged_deck" in lammps_run_plan(args, run_id="test")[1]


def test_lammps_typed_project_to_rdf(tmp_path, monkeypatch):
    from pathlib import Path

    from chem_compute_md.lammps_project import LammpsProjectEngine

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools" / "mcp"))
    monkeypatch.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path))
    from mcp_router_call import chem_compute_call_tool

    data = (
        DATA.replace("1 atom types", "2 atom types")
        .replace("1 39.95", "1 39.95\n2 39.95")
        .replace("1 1 1 1 1\n2 1 6 6 6", "2 2 6 6 6\n1 1 1 1 1")
    )
    deck = DECK.replace(
        "type x y z", "type element x y z\ndump_modify frames element Ar Ar"
    ).replace("pair_coeff 1 1", "pair_coeff * *")

    def preview(text):
        return chem_compute_call_tool(
            dict(
                server="md-engine",
                tool="md_engine_lammps_protocol_preview",
                arguments=dict(deck=text, input_names=["input.data"], data_text=data),
            )
        )["result"]

    for wrong in ("Ar", "Ar X", "Ar Ar Ar"):
        assert preview(deck.replace("Ar Ar", wrong))["status"] == "BLOCK"
    assert (
        preview(
            deck.replace(
                "dump_modify frames element Ar Ar", "run 10\ndump_modify frames element Ar Ar"
            )
        )["status"]
        == "BLOCK"
    )
    protocol = preview(deck)["protocol"]
    adapter = LammpsProjectEngine(None)
    args = dict(parameters=dict(lammps_protocol={}), input_file="input.in", resources={})
    prepared = adapter.check({"input.in": deck.encode(), "input.data": data.encode()}, args)
    assert prepared["lammps_observations"] == protocol
    args["_project_preparation_plan"] = {"check": prepared}
    (tmp_path / "log.lammps").write_text(
        "units real\nPer MPI rank memory allocation (min/avg/max) = 1 | 1 | 1\n"
        "Step Temp\n0 298\n100 302\nLoop time of 1 on 1 procs for 100 steps with 2 atoms\n"
    )
    assert "interface_inputs" not in adapter.parse(tmp_path, args)
    path = tmp_path / protocol["trajectory"]
    raw = "".join(
        f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n0 20\n0 20\n0 20\nITEM: ATOMS id type element x y z\n2 2 Ar 6 6 6\n1 1 Ar 1 1 1\n"
        for step in range(0, 101, 10)
    )
    path.write_text(raw)
    handoff = adapter.parse(tmp_path, args)["interface_inputs"]

    def rdf():
        return chem_compute_call_tool(
            dict(
                server="md-analysis",
                tool="md_analysis_interface",
                arguments=dict(
                    **handoff,
                    detail="rdf",
                    discard_ps=0,
                    stride=1,
                    rdf_sites=dict(reference=[0], neighbors=[1]),
                    rdf_edges_nm=[0, 0.8, 0.95],
                ),
            )
        )

    reply = rdf()
    assert reply["status"] == "ok", str(reply)[:500]
    assert reply["result"]["lammps_type_evidence"]["prepared_id_types_matched"]
    assert reply["result"]["rdf"]["pair_counts"] == [0, 11]
    for wrong in (
        raw.replace("2 2 Ar", "2 1 Ar").replace("1 1 Ar", "1 2 Ar"),
        raw.replace("2 2 Ar", "3 2 Ar"),
    ):
        path.write_text(wrong)
        rejected = rdf()
        assert rejected["status"] == "error" and "prepared data IDs and types" in str(rejected)
