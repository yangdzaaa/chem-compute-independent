"""AIMD producer, method evidence and supervised handoff through source MCP."""

import ast
import asyncio
import hashlib
import sqlite3
from io import StringIO
from pathlib import Path

import ase
import numpy as np
import pytest
from ase.io import read
from ase.units import create_units
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router

_HEADER = """     Program PWSCF v.7.4.1
     number of atoms/cell      =            2
     number of atomic types    =            2
     celldm(1)=  10.000000000
     crystal axes:
               a(1) = (   1.000000   0.000000   0.000000 )
               a(2) = (   0.000000   1.000000   0.000000 )
               a(3) = (   0.000000   0.000000   1.000000 )

     site n.     atom                  positions (alat units)
         1           O   tau(   1) = (   0.0000000   0.0000000   0.0000000  )
         2           H   tau(   2) = (   0.3000000   0.0000000   0.0000000  )
"""
_RESULTS = """!    total energy              =    -21.2 Ry
     convergence has been achieved in  8 iterations

     Forces acting on atoms (Ry/au):

     atom    1 type  1   force =     0.01000000    0.02000000    0.00000000
     atom    2 type  2   force =    -0.01000000   -0.02000000    0.00000000

          total   stress  (Ry/bohr**3)                   (kbar)     P= 0
   0.00001000   0.00000100   0.00000200        0.00      0.00      0.00
   0.00000100   0.00003000   0.00000300        0.00      0.00      0.00
   0.00000200   0.00000300   0.00002000        0.00      0.00      0.00
"""
_INPUT = """&CONTROL
  calculation = 'MODE'
/
&SYSTEM
  ibrav = 0, nat = 2, ntyp = 2
/
&ELECTRONS
/
ATOMIC_SPECIES
O 16 O.upf
H 1 H.upf
CELL_PARAMETERS bohr
10 0 0
0 10 0
0 0 10
ATOMIC_POSITIONS crystal
O 0.0 0.0 0.0
H 0.3 0.0 0.0
K_POINTS gamma
"""


async def _discover(client):
    servers = await client.call_tool("chem_compute_list_servers", {"compact": True})
    assert "md-analysis" in servers.structuredContent["servers"]
    catalog = await client.call_tool(
        "chem_compute_list_tools",
        dict(
            server="md-analysis",
            tools=[TOOL, "md_analysis_bias"],
            detail="full",
        ),
    )
    return {entry["name"]: entry["inputSchema"] for entry in catalog.structuredContent["tools"]}


async def _example(client, payload):
    reply = await client.call_tool(
        "chem_compute_call_tool", dict(server="md-analysis", tool=TOOL, arguments=payload)
    )
    return reply.structuredContent


def test_native_verlet_history_rejects_a_periodic_image_shift():
    from chem_compute_md.aimd_qe_checkpoint import verlet_geometry

    units = create_units("2006")
    cell = np.eye(3) * 10 * units.Bohr
    last = ase.Atoms("H", positions=[[0, 0, 0]], cell=cell, pbc=True)
    next_frame = last.copy()
    next_frame.positions[0, 0] = units.Bohr
    native_mass = units._amu / (2 * units._me)

    def history(image):
        return f"1 1 -1 {image} 0 0 0 0 0 100 100 {native_mass} {native_mass} 0.001 0 0 0".encode()

    args = dict(step=1, dt=1, last=last, output=next_frame, alat=10, masses=np.ones(1))
    np.testing.assert_allclose(verlet_geometry(history(0.1), **args), next_frame.positions)
    with pytest.raises(ValueError, match="geometry disagrees"):
        verlet_geometry(history(1.1), **args)


def test_pwscf_restart_xml_binds_evaluation_before_the_unfinished_tail(tmp_path):
    project = tmp_path.resolve()
    (project / "md.pwi").write_text(
        _INPUT.replace("MODE", "md")
        .replace(
            "calculation = 'md'",
            "calculation = 'md'\n  restart_mode = 'restart'\n  dt = 20.67068667",
        )
        .replace("O 0.0 0.0 0.0", "O 0.0 0.0 0.0  0 0 0")
        + "\nCONSTRAINTS\n1\ndistance 1 2 3.0\n"
    )
    log = (
        _HEADER
        + _RESULTS
        + "\n Entering Dynamics: iteration = 5\n time = 0.0050 pico-seconds\n"
        + "\nATOMIC_POSITIONS (crystal)\nO 0 0 0\nH .42 0 0\n"
        + "\n!    total energy = -22.1 Ry\n     Program stopped by user request\n JOB DONE.\n"
    )
    xml = """<qes:espresso xmlns:qes="http://www.quantum-espresso.org/ns/qes/qes-1.0">
    <step>
      <scf_conv><convergence_achieved>true</convergence_achieved></scf_conv>
      <atomic_structure nat="2" alat="10">
        <atomic_positions><atom name="O" index="1">0 0 0</atom>
          <atom name="H" index="2">4 0 0</atom></atomic_positions>
        <cell><a1>10 0 0</a1><a2>0 10 0</a2><a3>0 0 10</a3></cell>
      </atomic_structure>
      <total_energy><etot>-10.6</etot></total_energy>
      <forces>.005 .01 0 -.005 -.01 0</forces>
      <stress>.000005 .0000005 .000001 .0000005 .000015 .0000015 .000001 .0000015 .000010</stress>
    </step>
    <exit_status>255</exit_status>
    </qes:espresso>"""
    (project / "md.pwo").write_text(log)
    (project / "md.xml").write_text(xml)
    segment = dict(
        format="qe_pw_output",
        path="md.pwo",
        input_path="md.pwi",
        first_native_step=4,
        timestep_fs=1,
        qe_xml_path="md.xml",
        source_kind="synthetic",
    )

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert "qe_xml_path" in schemas[TOOL]["$defs"]["Segment"]["properties"]

            async def ingest(store, source=segment):
                return await _call(
                    client, project, "ingest", execute=True, store_path=store, segments=[source]
                )

            denied = await ingest(
                "missing.db", {key: value for key, value in segment.items() if key != "qe_xml_path"}
            )
            assert "requires XML" in denied["result"]["error"]["message"]
            (project / "md.xml").write_text(xml.replace("-10.6", "-11"))
            denied = await ingest("wrong-energy.db")
            assert "energy disagree" in denied["result"]["error"]["message"]
            (project / "md.xml").write_text(xml.replace('name="H" index="2"', 'name="H" index="1"'))
            denied = await ingest("wrong-atom.db")
            assert "atom identifiers disagree" in denied["result"]["error"]["message"]
            (project / "md.xml").write_text(xml)
            (project / "md.pwo").write_text(log.replace("0.0050", "0.0040"))
            denied = await ingest("wrong-time.db")
            assert "native time disagrees" in denied["result"]["error"]["message"]
            (project / "md.pwo").write_text(log)
            assert _ok(await ingest("verified.db"))["frame_count"] == 1
            frame = _ok(await _call(client, project, "frame", store_path="verified.db", step=4))
            assert frame["scf"] == "converged" and frame["time_fs"] == 4
            assert frame["positions_angstrom"][1][0] == pytest.approx(4 * create_units("2006").Bohr)
            evidence = _ok(await _call(client, project, "inspect", store_path="verified.db"))
            pairing = evidence["segments"]["items"][0]["companions"]["pwscf"]
            assert pairing["native_exit_status"] == 255
            assert pairing["input_metadata"]["sampling_declarations"] == {
                "ion_dynamics": None,
                "ion_temperature": None,
                "constraints_card": True,
                "fixed_coordinate_atoms": [0],
                "external_bias": "unverified",
            }

    asyncio.run(run())


def test_pwscf_source_to_static_qe_label_and_mlp(tmp_path):
    from chem_compute_ml.mlp_fitting_data import labeled_frames_from_extxyz

    project = tmp_path.resolve()
    prefix = (
        _HEADER
        + _RESULTS
        + (
            "\n Entering Dynamics: iteration = 1\n time = 0.0010 pico-seconds\n"
            "\nATOMIC_POSITIONS (crystal)\nO 0 0 0\nH .4 0 0\n\n"
        )
    )
    native = prefix + _RESULTS + "\n JOB DONE.\n"
    (project / "md.pwi").write_text(_INPUT.replace("MODE", "md"))
    (project / "md.pwo").write_text(prefix)
    (project / "label.pwo").write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
    sample = skill_example("chem-md-real-compute-runbook", TOOL, case="pwscf-replay")
    sample["project_root"] = str(project)
    static = skill_example("chem-md-real-compute-runbook", TOOL, case="qe-static-geometry")
    static["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert (
                "qe_pw_output" in schemas[TOOL]["$defs"]["Segment"]["properties"]["format"]["enum"]
            )
            assert "colvar" in schemas[TOOL]["$defs"]["BiasEvidence"]["properties"]
            rejected = await _example(client, sample)
            assert rejected["result"]["error"]["code"] == "qe_output_unusable"
            assert "JOB DONE" in rejected["result"]["error"]["message"]
            (project / "md.pwo").write_text(prefix + "\n JOB DONE.\n" + _RESULTS)
            mismatched = await _example(client, sample)
            assert "JOB DONE" in mismatched["result"]["error"]["message"]
            for original, wrong in [
                ("Ry/au", "eV/Angstrom"),
                ("Ry/bohr**3", "hartree/bohr**3"),
                ("-21.2 Ry", "-21.2 Ry\n!    total energy = -41 eV"),
            ]:
                (project / "md.pwo").write_text(native.replace(original, wrong))
                rejected = await _example(client, sample)
                assert "unit" in rejected["result"]["error"]["message"]
            (project / "md.pwo").write_text(native)
            assert _ok(await _example(client, sample))["frame_count"] == 2
            a = _ok(await _call(client, project, "frame", store_path="qe.db", step=0))
            second = _ok(await _call(client, project, "frame", store_path="qe.db", step=1))
            assert second["scf"] == "converged" and second["time_fs"] == 1
            assert "temperature_k" not in second["thermo"]
            u = create_units("2006")
            assert second["positions_angstrom"][1][0] == pytest.approx(4 * u.Bohr)
            assert a["force_source"] == "qe_pwscf" and a["stress_source"] == "qe_pwscf"
            assert a["thermo"]["qe_total_energy_ev"] == pytest.approx(-21.2 * u.Ry)
            assert a["forces_ev_per_angstrom"][0] == pytest.approx(
                [0.01 * u.Ry / u.Bohr, 0.02 * u.Ry / u.Bohr, 0]
            )
            assert a["stress_ev_per_angstrom3"] == pytest.approx(
                [-x * 1e-6 * u.Ry / u.Bohr**3 for x in (10, 30, 20, 3, 2, 1)]
            )
            temperature_prefix = (
                _HEADER
                + _RESULTS
                + "\n temperature           =         100.00000000 K\n"
                + "\n Entering Dynamics: iteration = 1\n time = 0.0010 pico-seconds\n"
                + "\nATOMIC_POSITIONS (crystal)\nO 0 0 0\nH .4 0 0\n\n"
            )
            temperature_output = (
                temperature_prefix
                + _RESULTS
                + "\n temperature           =         110.00000000 K\n JOB DONE.\n"
            )
            (project / "temperature.pwo").write_text(temperature_output)
            temperature_segment = dict(
                format="qe_pw_output",
                path="temperature.pwo",
                input_path="md.pwi",
                source_kind="native_output",
                task_ref="qe-temperature",
                method_ref="qe-pbe",
                timestep_fs=1,
            )
            assert _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="temperature.db",
                    segments=[temperature_segment],
                )
            )["frame_count"] == 2
            temperature_frame = _ok(
                await _call(client, project, "frame", store_path="temperature.db", step=1)
            )
            assert temperature_frame["thermo"]["temperature_k"] == pytest.approx(110)
            chosen = _ok(await _example(client, static))
            assert "qe_input_constraints" not in chosen  # no explicit flags in md.pwi
            frame = chosen["frames"][0]
            geometry = frame["static_geometry"]
            assert geometry["required_run_type"] == "calculation='scf', ibrav=0"
            assert geometry["atom_order"] == "same_as_selection"
            cards = (project / "selected" / geometry["filename"]).read_bytes()
            assert chosen["file_sha256"][geometry["filename"]] == hashlib.sha256(cards).hexdigest()
            control = _INPUT.split("CELL_PARAMETERS", 1)[0].replace("MODE", "scf")
            label_input = control + cards.decode() + "K_POINTS gamma\n"
            (project / "label.pwi").write_text(label_input)
            ase_frame = read(StringIO(label_input), format="espresso-in")
            assert ase_frame.get_chemical_symbols() == a["symbols"]
            assert ase_frame.positions.tolist() == a["positions_angstrom"]
            spec = dict(
                format="qe_pw_output",
                path="label.pwo",
                input_path="label.pwi",
                source_kind="native_output",
                task_ref="qe-single",
                method_ref="qe-pbe",
            )
            # A knowingly synthesized label keeps synthetic evidence in the MLP receipt.
            spec["source_kind"] = "synthetic"
            assert (
                _ok(
                    await _call(
                        client,
                        project,
                        "ingest",
                        store_path="label.db",
                        execute=True,
                        segments=[spec],
                    )
                )["frame_count"]
                == 1
            )
            label = dict(
                frame_id=frame["frame_id"],
                label_step=0,
                label_store_path="label.db",
                source_to_label_atom_index=[0, 1],
            )
            bind = dict(
                store_path="qe.db",
                destination="training",
                execute=True,
                method_ref="qe-pbe",
                selection_manifest_path="selected/manifest.json",
                selection_manifest_sha256=chosen["manifest_sha256"],
                energy_kind="potential_ev",
                labels=[label],
                mlp_backfill=dict(split="train", energy_reference="qe-pbe-total-energy"),
            )
            grounded = _ok(await _call(client, project, "bind", **bind))
            # Binding via a store reference must not bypass the standalone label check.
            point = (
                "     number of k points=     1\n"
                "                       cart. coord. in units 2pi/alat\n"
                "        k(    1) = (   0.5000000   0.0000000   0.0000000), wk =   2.0000000\n"
            )
            (project / "wrong.pwo").write_text(_HEADER + point + _RESULTS + "\n JOB DONE.\n")
            _ok(await _call(client, project, "ingest", store_path="off-grid.db", execute=True,
                            segments=[dict(spec, path="wrong.pwo")]))
            wrong_grid = await _call(
                client, project, "bind",
                **dict(bind, destination="wrong-grid", labels=[dict(label, label_store_path="off-grid.db")]),
            )
            assert "off_grid" in wrong_grid["result"]["rejected"][0]["reason"]
            assert not list((project / "wrong-grid").glob("*.extxyz"))
            wrong_mapping = await _call(
                client,
                project,
                "bind",
                **(
                    bind
                    | {
                        "destination": "rejected-training",
                        "labels": [label | {"source_to_label_atom_index": [0, 0]}],
                    }
                ),
            )
            assert wrong_mapping["result"]["status"] == "partial"
            assert "complete zero-based permutation" in wrong_mapping["result"]["rejected"][0][
                "reason"
            ]
            assert not list((project / "rejected-training").glob("*.extxyz"))
            binding = grounded["mlp_bindings"][frame["filename"]]
            labels_read = labeled_frames_from_extxyz(
                (project / "training" / frame["filename"]).read_text(),
                binding["source"]["source_sha256"],
                [binding],
            )
            assert labels_read[0]["trajectory_id"] == "qe-test"
            assert labels_read[0]["source"]["evidence_kind"] == "synthetic"
            assert grounded["label_stores_read"] == 1
            feedback = dict(
                selection_manifest_path="selected/manifest.json",
                selection_manifest_sha256=chosen["manifest_sha256"],
                training_manifest_path="training/manifest.json",
                training_manifest_sha256=grounded["manifest_sha256"],
                split="train",
            )
            proposals = _ok(
                await _call(
                    client,
                    project,
                    "select",
                    store_path="qe.db",
                    feedback=feedback,
                    options=dict(minimum_spacing_fs=1, converged_only=True),
                )
            )
            assert [item["step"] for item in proposals["frames"]] == [1]
            isolated = await _call(
                client,
                project,
                "select",
                store_path="qe.db",
                feedback=feedback | {"split": "test"},
                options=dict(minimum_spacing_fs=1, converged_only=True),
            )
            assert "feedback split disagrees" in isolated["result"]["message"]
            wrong = native.replace("atom    2 type  2", "atom    1 type  2")
            (project / "md.pwo").write_text(wrong)
            invalid = await _call(
                client,
                project,
                "ingest",
                store_path="wrong.db",
                execute=True,
                segments=sample["request"]["segments"],
            )
            assert "force atom indices" in invalid["result"]["error"]["message"]
            (project / "md.pwo").write_text(native)
            again = _ok(await _example(client, sample))
            assert again["normalized_source_frames_read"] == 0

    asyncio.run(run())


def test_signed_bias_terms_and_metadynamics_handoff(tmp_path):
    project = tmp_path.resolve()
    (project / "run.inp").write_text(
        "&GLOBAL\nRUN_TYPE MD ! author's annotation\n&END GLOBAL\n"
        "&MOTION\n&MD\nENSEMBLE NVT\nTIMESTEP [ps] 0.001\n&END MD\n"
        "&CONSTRAINT\n&COLLECTIVE\nCOLVAR 1\n&END COLLECTIVE\n&END CONSTRAINT\n"
        "&FREE_ENERGY\n&METADYN\nUSE_PLUMED T\n&END METADYN\n&END FREE_ENERGY\n&END MOTION\n"
    )
    xyz, log = project / "pos.xyz", project / "run.out"
    xyz.write_text(
        "".join(f"2\ni={step}, time={step}, E=-2\nO 7.5 0 0\nH 0.5 0 0\n" for step in range(4))
    )
    log.write_text(
        "".join(
            f" *** SCF run converged ***\n ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {step}\n MD| Potential energy [hartree] -2\n"
            for step in range(4)
        )
    )
    path = project / "constraint.csv"
    sample = skill_example("chem-md-real-compute-runbook", TOOL, case="blue-moon-evidence")
    sample["project_root"] = str(project)
    request = sample["request"]

    def set_table(header, rows):
        body = header + "\n" + "".join(",".join(map(str, row)) + "\n" for row in rows)
        path.write_text(body)
        request["observation_sha256"] = hashlib.sha256(body.encode()).hexdigest()

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert "BiasEvidence" in schemas[TOOL]["$defs"]
            segment = dict(
                format="cp2k_xyz",
                path=xyz.name,
                log_path=log.name,
                input_path="run.inp",
                fixed_cell_angstrom=[[8, 0, 0], [0, 8, 0], [0, 0, 8]],
                timestep_fs=1,
                expected_last_step=3,
            )
            bad = await _call(
                client,
                project,
                "ingest",
                execute=True,
                store_path="bad.db",
                segments=[segment | {"timestep_fs": 2}],
            )
            assert bad["result"]["error"]["code"] == "cp2k_input_timestep_conflict"
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="constraint.db",
                    segments=[segment],
                )
            )
            checked = _ok(await _call(client, project, "inspect", store_path="constraint.db"))
            evidence = checked["segments"]["items"][0]["companions"]["cp2k_input"]
            assert evidence["ensemble"] == "NVT" and evidence["timestep_fs"] == 1
            assert evidence["sampling_declarations"] == {
                "constraint_sections": ["COLLECTIVE", "CONSTRAINT"],
                "bias_sections": ["FREE_ENERGY/METADYN"],
                "use_plumed": "T",
            }
            rows = [(0, 0, 1, 2, 1, 1), (1, 1, 1, 3, 2, 1), (2, 2, 1, 4, 1, 1)]
            columns = "step,time_fs,cv,lambda,metric_weight,metric_correction"
            set_table(columns, [rows[0], (1, 1.5, 1, 3, 2, 1)])
            denied = await _example(client, sample)
            assert "step/time is not aligned" in denied["result"]["message"]
            set_table(columns, rows)
            blue = _ok(await _example(client, sample))
            assert blue["weighted_gradient"] == pytest.approx(-2)
            assert blue["metric_weight_ess"] == pytest.approx(16 / 6)
            assert blue["gradient_unit"] == "kJ/mol/angstrom"
            options = request["options"]
            options["method"] = dict(
                kind="umbrella", center=1.5, k_kj_mol_per_cv2=8, bias_tolerance_kj_mol=1e-8
            )
            set_table("step,time_fs,cv,bias", [(i, i, 1, 2) for i in range(4)])
            assert "harmonic window" in (await _example(client, sample))["result"]["message"]
            set_table("step,time_fs,cv,bias", [(i, i, 1, 1) for i in range(4)])
            umbrella = _ok(await _example(client, sample))
            assert umbrella["wham_window"]["samples"] == [1] * 4
            options["method"]["center"] = 0.5
            left = _ok(await _example(client, sample))
            harmonic = await client.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_bias",
                    arguments=dict(
                        edges=[0.5, 0.9, 1.1, 1.6],
                        temperature_k=300,
                        cv_unit="angstrom",
                        windows=[left["wham_window"], umbrella["wham_window"]],
                    ),
                ),
            )
            assert _ok(harmonic.structuredContent)["pmf_kj_mol"] == [None, 0.0, None]
            options["method"] = dict(kind="well_tempered_metadynamics", bias_factor=8)
            set_table("step,time_fs,cv,bias,offset_ct", [(i, i, 1, i + 2, i) for i in range(4)])
            meta = _ok(await _example(client, sample))
            assert meta["metadynamics"]["rbias_kj_mol"] == [2] * 4
            pmf = await client.call_tool(
                "chem_compute_call_tool",
                dict(
                    server="md-analysis",
                    tool="md_analysis_bias",
                    arguments=dict(
                        edges=[0.5, 0.9, 1.1, 1.5],
                        temperature_k=300,
                        cv_unit="angstrom",
                        metadynamics=meta["metadynamics"],
                    ),
                ),
            )
            result = _ok(pmf.structuredContent)
            assert result["weight_ess"] == pytest.approx(4)
            path.write_text(path.read_text() + "\n")
            corrupt = await _example(client, sample)
            assert "hash or byte budget mismatch" in corrupt["result"]["message"]

    asyncio.run(run())


def test_event_persistence_respects_gaps_and_physical_time(tmp_path):
    project = tmp_path.resolve()
    path = project / "events.xyz"
    path.write_text(
        "".join(
            f"2\ni={step}, time={time}, E=-2\nO 7.9 0 0\nH {(7.9 + distance) % 8} 0 0\n"
            for step, time, distance in (
                (0, 0, 1.5),
                (1, 1, 0.6),
                (2, 2, 1.4),
                (3, 3, 0.6),
                (5, 5, 1.4),
                (6, 6, 1.4),
                (7, 6.5, 1.05),
                (8, 7, 0.6),
                (9, 7.5, 0.5),
                (10, 8.25, 0.6),
            )
        )
    )
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="persistent-contact-change")
    example["project_root"] = str(project)

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert "persistence_fs" in schemas[TOOL]["$defs"]["PairEvent"]["properties"]
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    store_path="events.db",
                    execute=True,
                    segments=[
                        dict(
                            format="cp2k_xyz",
                            path=path.name,
                            expected_last_step=10,
                            fixed_cell_angstrom=[[8, 0, 0], [0, 8, 0], [0, 0, 8]],
                        )
                    ],
                )
            )
            result = _ok(await _example(client, example))
            assert result["event_page"]["count"] == 1
            item = result["event_page"]["items"][0]
            # The gap resets classification, and the deadband gives no outside witness.
            assert item["direction"] == "enter"
            assert item["before_source"]["step"] == 6
            assert item["entry_source"]["step"] == 8
            assert item["confirmation_source"]["step"] == 10
            assert item["persistence_frames"] == 3 and item["persistence_fs"] == 1.25
            assert item["second_atom_image_shift"] == [1, 0, 0]

    asyncio.run(run())


def test_pwscf_cell_and_failed_scf_are_aligned_to_distinct_geometry(tmp_path):
    project = tmp_path.resolve()
    (project / "variable.pwi").write_text(_INPUT.replace("MODE", "vc-md"))
    failed = "     convergence NOT achieved after 100 iterations: stopping\n"
    aligned = (
        _HEADER
        + _RESULTS
        + (
            "\n Entering Dynamics: iteration = 1\n"
            "\nCELL_PARAMETERS (bohr)\n11 0 0\n0 10 0\n0 0 10\n\n"
            "ATOMIC_POSITIONS (crystal)\nO 0 0 0\nH .4 0 0\n\n"
        )
        + failed
        + "\n JOB DONE.\n"
    )
    output = project / "variable.pwo"
    spec = dict(
        format="qe_pw_output",
        path=output.name,
        input_path="variable.pwi",
        expected_last_step=1,
        timestep_fs=1,
        source_kind="synthetic",
    )

    async def run():
        async with _router(project) as client:
            await _discover(client)

            async def submit(store):
                return await _call(
                    client,
                    project,
                    "ingest",
                    store_path=store,
                    execute=True,
                    segments=[spec],
                )

            output.write_text(aligned.replace("\nATOMIC_POSITIONS", "\n\nATOMIC_POSITIONS"))
            bad = await submit("variable.db")
            assert "cell card is not aligned" in bad["result"]["error"]["message"]
            output.write_text(aligned)
            assert _ok(await submit("variable.db"))["frame_count"] == 2
            frame = _ok(await _call(client, project, "frame", store_path="variable.db", step=1))
            assert frame["scf"] == "failed"
            assert frame["cell_angstrom"][0][0] == pytest.approx(11 * create_units("2006").Bohr)
            assert frame["thermo"] == {} and frame["forces_ev_per_angstrom"] is None
            analysis = _ok(await _call(client, project, "analyze", store_path="variable.db"))
            assert analysis["frames"] == analysis["excluded_scf_frames"] == 1
            output.write_text(aligned.replace(_RESULTS, _RESULTS * 2, 1))
            ambiguous = await submit("ambiguous.db")
            assert "multiple electronic evaluations" in ambiguous["result"]["error"]["message"]

    asyncio.run(run())


def test_pwscf_ase_public_stdout_excerpt_through_mcp(tmp_path):
    fixture = Path(ase.__file__).parent / "test/fio/test_espresso.py"
    if not fixture.is_file():
        pytest.skip("ASE installation excludes public PWscf fixture")
    document = ast.parse(fixture.read_text())
    legacy = next(
        ast.literal_eval(node.value)
        for node in document.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "pw_output_text"
            for target in node.targets
        )
    )
    project = tmp_path.resolve()
    excerpt = project / "ase-excerpt.pwo"
    expected = read(StringIO(legacy), index=":", format="espresso-out")

    async def run():
        async with _router(project) as client:
            await _discover(client)
            segment = dict(format="qe_pw_output", path=excerpt.name, source_kind="replay")
            excerpt.write_text(legacy)
            incomplete = await _call(
                client,
                project,
                "ingest",
                execute=True,
                store_path="replay.db",
                segments=[segment],
            )
            assert "JOB DONE" in incomplete["result"]["error"]["message"]
            # ASE's excerpt omits the footer. Exercise closed replay with a fixture footer.
            excerpt.write_text(legacy + "\n JOB DONE.\n")
            receipt = _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="replay.db",
                    segments=[segment],
                )
            )
            assert receipt["frame_count"] == len(expected) == 2
            for step, atoms in enumerate(expected):
                frame = _ok(
                    await _call(client, project, "frame", store_path="replay.db", step=step)
                )
                assert frame["source_calculation_mode"] == "ionic_steps"
                assert frame["cell_angstrom"] == pytest.approx(atoms.cell.array)
                assert frame["forces_ev_per_angstrom"] == pytest.approx(atoms.get_forces())
                assert frame["stress_ev_per_angstrom3"] == pytest.approx(atoms.get_stress())
                assert frame["thermo"]["electronic_free_energy_ev"] == pytest.approx(
                    atoms.get_potential_energy()
                )

    asyncio.run(run())


def test_pwscf_type_order_and_declared_if_pos_survive_replay(tmp_path):
    # Two species labels share an element. File atom order differs from type order.
    deck = (
        _INPUT.replace("MODE", "scf")
        .replace("O 16 O.upf", "Fe1 56 Fe.upf")
        .replace("H 1 H.upf", "Fe2 56 Fe.upf")
        .replace("O 0.0 0.0 0.0", "Fe2 0.0 0.0 0.0 0 1 0")
        .replace("H 0.3 0.0 0.0", "Fe1 0.3 0.0 0.0 1 1 1")
    )
    header = _HEADER.replace(" O   tau", " Fe2 tau").replace(" H   tau", " Fe1 tau")
    forces = _RESULTS.replace("1 type  1", "1 type  2").replace("2 type  2", "2 type  1")
    (tmp_path / "fe.pwi").write_text(deck)
    output = tmp_path / "fe.pwo"
    closed = header + forces + "\n JOB DONE.\n"
    output.write_text(closed)
    spec = dict(format="qe_pw_output", path="fe.pwo", input_path="fe.pwi", source_kind="synthetic", expected_last_step=0)

    async def run():
        async with _router(tmp_path) as client:
            async def ingest(name, source=spec, **kwargs):
                return (await _call(
                    client, tmp_path, "ingest", execute=True, store_path=name, segments=[source], **kwargs
                ))["result"]

            async def review(name):
                report = _ok(await _call(client, tmp_path, "inspect", store_path=name))
                return report["segments"]["items"][0]["companions"]["pwscf"]

            assert (await ingest("fe.db"))["frame_count"] == 1
            info = await review("fe.db")
            assert info["force_type_check"] == "observed_rows_match_input"
            assert info["site_label_check"] == "matched"
            assert info["input_metadata"]["sites"] == dict(
                species_labels_in_type_order=["Fe1", "Fe2"],
                atom_types_1based=[2, 1],
                explicit_cartesian_if_pos=[
                    dict(atom_1based=1, if_pos=[0, 1, 0]),
                    dict(atom_1based=2, if_pos=[1, 1, 1]),
                ],
            )
            frame = _ok(await _call(client, tmp_path, "frame", store_path="fe.db", step=0))
            u = create_units("2006")
            assert frame["symbols"] == ["Fe", "Fe"]
            assert frame["thermo"]["potential_ev"] == pytest.approx(-21.2 * u.Ry)
            assert frame["positions_angstrom"][1] == pytest.approx([3 * u.Bohr, 0, 0])
            # Input constraints must not replace the native force components with zero.
            assert frame["forces_ev_per_angstrom"][0] == pytest.approx(
                np.array([0.01, 0.02, 0]) * u.Ry / u.Bohr
            )
            with sqlite3.connect(tmp_path / "fe.db") as db:
                db.execute("UPDATE segments SET audit=json_set(audit, '$.parser_version', ?)",
                           ("chem.compute.md.native-evidence.v2",))
            db.close()
            assert (await ingest("fe.db"))["parser_refresh_from_segment"] == 0
            fresh = await ingest("fe.db", replace_changed_suffix=True)
            assert fresh["normalized_source_frames_read"] == 1
            assert "parser_refresh_from_segment" not in fresh and await review("fe.db") == info
            assert (await ingest("fe.db"))["normalized_source_frames_read"] == 0

            output.write_text(closed.replace(" Fe2 tau", " Fe1 tau"))
            assert "species label Fe1" in (await ingest("label.db"))["error"]["message"]
            output.write_text(closed.replace("tau(   1)", "tau(   2)"))
            assert "site number" in (await ingest("number.db"))["error"]["message"]
            output.write_text(closed.replace(" Fe2 tau", " Fe  tau"))
            assert (await ingest("less.db"))["frame_count"] == 1
            assert (await review("less.db"))["site_label_check"] == "incomplete"
            output.write_text(closed.replace("1 type  2", "1 type  1"))
            bad = await ingest("bad.db")
            assert bad["frame_count"] == 0 and "force type 1" in bad["error"]["message"]
            unpaired = {k: v for k, v in spec.items() if k != "input_path"}
            assert (await ingest("unpaired.db", unpaired))["frame_count"] == 1
            assert (await review("unpaired.db"))["force_type_check"] == "no_input"
            output.write_text(header + forces.partition("     Forces acting")[0] + " JOB DONE.\n")
            assert (await ingest("energy.db"))["frame_count"] == 1
            assert (await review("energy.db"))["force_type_check"] == "no_force_table"
            (tmp_path / "fe.pwi").write_text(deck.replace(" 0 1 0\n", " 0 2 0\n"))
            assert "if_pos" in (await ingest("invalid.db"))["error"]["message"]

    asyncio.run(run())


def test_qe_boundary_reimport_keeps_native_observation_but_changes_frame_id(tmp_path):
    (tmp_path / "scf.pwi").write_text(_INPUT.replace("MODE", "scf"))
    (tmp_path / "scf.pwo").write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
    (tmp_path / "clock.csv").write_text("step,time_fs\n0,0\n")
    spec = dict(time_path="clock.csv", format="qe_pw_output", path="scf.pwo", input_path="scf.pwi", source_kind="synthetic")
    slab = spec | dict(pbc=[True, True, False])

    async def run():
        async with _router(tmp_path) as client:
            async def ingest(store, segment):
                return await _call(client, tmp_path, "ingest", execute=True, store_path=store,
                                   segments=[segment])

            async def select(store, destination):
                result = _ok(await _call(
                    client, tmp_path, "select", store_path=store, detail="summary",
                    execute=True, destination=destination, options=dict(minimum_spacing_fs=1.0),
                ))
                return result["frames"][0]

            _ok(await ingest("old.db", spec))
            earlier = await select("old.db", "original")
            original = (tmp_path / "old.db").read_bytes()
            conflict = (await ingest("old.db", slab))["result"]
            assert conflict["error"]["stored_pbc"] == [True] * 3
            assert conflict["error"]["requested_pbc"] == slab["pbc"]
            assert "new store_path" in conflict["error"]["message"]
            assert not conflict["files_written"] and (tmp_path / "old.db").read_bytes() == original
            _ok(await ingest("new.db", slab))
            repeat = _ok(await ingest("new.db", slab))
            assert repeat["cached_segments"] == repeat["frame_count"] == 1
            corrected = await select("new.db", "corrected")
            assert earlier["frame_id"] != corrected["frame_id"]
            assert earlier["qe_observation"]["analysis_pbc"] == [True] * 3
            assert corrected["qe_observation"] == earlier["qe_observation"] | dict(analysis_pbc=slab["pbc"])

    asyncio.run(run())


def test_static_summary_distinguishes_qe_declarations_from_written_geometry(tmp_path):
    import json

    deck = (
        _INPUT.replace("MODE", "scf")
        .replace("O 0.0 0.0 0.0", "O 0.0 0.0 0.0 0 1 0")
        .replace("H 0.3 0.0 0.0", "H 0.3 0.0 0.0 0 0 0")
    )
    (tmp_path / "scf.pwi").write_text(deck)
    (tmp_path / "scf.pwo").write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
    spec = dict(format="qe_pw_output", path="scf.pwo", input_path="scf.pwi", step_offset=12,
                source_kind="synthetic", method_ref="qe-pbe", task_ref="reference")

    async def run():
        async with _router(tmp_path) as client:
            _ok(await _call(client, tmp_path, "ingest", execute=True, store_path="qe.db", segments=[spec]))
            for engine, fmt in (("vasp", "vasp"), ("cp2k", "xyz")):
                options = dict(static_steps=[12], static_geometry_format=engine)
                if engine == "vasp":
                    options["vasp_species_order"] = ["H", "O"]
                result = _ok(await _call(
                    client, tmp_path, "select", execute=True, store_path="qe.db",
                    options=options, destination=engine,
                ))
                [row] = result["frames"]
                assert row["step"] == 12 and row["source"]["native_step"] == 0
                assert row["source_scf"] == "converged"
                assert row["source"]["segment"] == 0 and row["source"]["method_ref"] == "qe-pbe"
                [review] = result["qe_input_constraints"]
                assert review["segment"] == 0 and review["applied_to_static_geometry"] is False
                assert review["basis"] == "cartesian"
                order = [1, 0] if engine == "vasp" else [0, 1]
                mask = [[0, 1, 0], [0, 0, 0]]
                assert review["explicit_if_pos"] == [
                    dict(target_atom_1based=i, source_atom_1based=j+1, if_pos=mask[j])
                    for i, j in enumerate(order, 1)
                ]
                native = row["static_geometry"]
                bundle = json.loads(Path(result["manifest_path"]).read_text())
                assert bundle["frames"][0]["static_geometry"] == native
                exported = tmp_path / engine / native["filename"]
                assert hashlib.sha256(exported.read_bytes()).hexdigest() == bundle["file_sha256"][native["filename"]]
                atoms = read(exported, format=fmt)
                assert not atoms.constraints
                assert atoms.get_chemical_symbols() == [["O", "H"][j] for j in order]
                assert atoms.positions[:, 0] == pytest.approx(np.array([0, 3])[order] * create_units("2006").Bohr)

    asyncio.run(run())


def test_single_point_force_review_never_guesses_and_retains_atom_order(tmp_path):
    from chem_compute_md.aimd_models import Segment
    from chem_compute_md.aimd_pwscf import single_point_forces

    source, log = tmp_path / "aimd.in", tmp_path / "stdout.log"
    source.write_text(_INPUT.replace("MODE", "scf"))
    segment = Segment(format="qe_pw_output", path=log, input_path=source)

    def review(body, xml=None):
        log.write_text(_HEADER + body + "\n JOB DONE.\n")
        return single_point_forces(segment, xml)

    missing = review(_RESULTS.split("Forces acting")[0])
    assert missing["status"] == "not_printed" and "tprnfor" in missing["next"]
    assert missing["total_energy_ev"] == pytest.approx(-21.2 * create_units("2006").Ry)
    assert "atoms" not in missing and "max_atom_indices" not in missing
    tied = review(_RESULTS)
    assert tied["max_atom_indices"] == [0, 1]
    assert tied["xml_force_check"] == "not_sealed"
    mask = dict(
        symbols=["O", "H"], selective_free_direct=[[False]*3, [False, True, False]],
        periodic_boundary_flags=[True, True, False], source_poscar_sha256="a"*64, applied_to_pwscf=False,
    )
    restricted = single_point_forces(segment, None, mask)
    assert restricted["max_scope"] == "all_atoms_unprojected"
    assert restricted["source_groups"] == dict(fixed=[0], partially_free=[1], fully_free=[])
    assert "fully_free_max_atom_indices" not in restricted
    for a, b in zip(tied["atoms"], restricted["atoms"], strict=True):
        assert a["force_ev_per_angstrom"] == b["force_ev_per_angstrom"]
    mask["symbols"].reverse()
    mismatch = single_point_forces(segment, None, mask)
    assert mismatch["mobility_status"] == "source_atom_mapping_unverified"
    assert "source_groups" not in mismatch
    oxygen, hydrogen = tied["atoms"]
    assert (oxygen["symbol"], oxygen["atom_index"], oxygen["pwscf_atom_number"]) == ("O", 0, 1)
    assert hydrogen["force_ry_per_bohr"] == [-.01, -.02, 0.0]
    u = create_units("2006")
    assert tied["max_norm_ev_per_angstrom"] == pytest.approx(np.sqrt(.0005) * u.Ry / u.Bohr)
    xml = b"""<q:espresso xmlns:q="urn:qes" Units="Hartree atomic units"><output>
      <atomic_structure nat="2" alat="10">
        <atomic_positions><atom name="O" index="1">0 0 0</atom>
          <atom name="H" index="2">3 0 0</atom></atomic_positions>
        <cell><a1>10 0 0</a1><a2>0 10 0</a2><a3>0 0 10</a3></cell>
      </atomic_structure><forces>.005 .01 0 -.005 -.01 0</forces>
      </output><status>0</status></q:espresso>"""
    assert review(_RESULTS, xml)["xml_force_check"] == "matched"
    conflict = review(_RESULTS, xml.replace(b".005", b".010"))
    assert conflict["status"] == "review" and "max_atom_indices" not in conflict
    with pytest.raises(ValueError, match="force atom indices"):
        review(_RESULTS.replace("atom    2", "atom    1"))
    with pytest.raises(ValueError, match="native Cartesian"):
        review(_RESULTS.replace("Ry/au", "eV/angstrom"))


def test_force_validation_uses_exact_input_and_source_mask_not_qe_constraints(tmp_path):
    from chem_compute_md.aimd_models import Segment
    from chem_compute_md.aimd_pwscf import single_point_forces
    from chem_compute_md.aimd_qe_mesh import force_validation_frame

    source, log = tmp_path / "aimd.in", tmp_path / "stdout.log"
    header = _INPUT.replace("MODE", "scf").replace("ibrav", "occupations = 'fixed', ibrav")
    raw = (header.split("ATOMIC_POSITIONS")[0] + "K_POINTS gamma\nATOMIC_POSITIONS angstrom\n"
           "O 0 0 0\nH 1.5875316 0 0\n").encode()
    source.write_bytes(raw)
    log.write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
    mask = dict(
        symbols=["O", "H"], selective_free_direct=[[False]*3, [False, True, False]],
        periodic_boundary_flags=[True, True, False], source_poscar_sha256="a"*64, applied_to_pwscf=False,
    )
    segment = Segment(format="qe_pw_output", path=log, input_path=source)
    review = single_point_forces(segment, None, mask)
    record = dict(
        parsed_trajectory=dict(qe_single_point=dict(
            scf="converged", verification="stdout_only", periodic_boundary_flags=[True, True, False],
        )),
        output_artifacts={name: dict(sha256=hashlib.sha256(data).hexdigest()) for name, data in (
            ("aimd.in", raw), ("O.upf", b"O"), ("H.upf", b"H"), ("stdout.log", log.read_bytes())
        )},
        run_id="test", attempt=1, reported_version="7.4.1", executable={"sha256": "b"*64},
        receipt_sha256="c"*64, qe_source_mobility=mask,
    )
    frame = force_validation_frame(record, review, raw)
    assert frame["geometry"]["positions_angstrom"][1][0] == 1.5875316
    assert frame["geometry"]["pbc"] == [True]*3
    assert frame["active_mask"] == mask["selective_free_direct"] and frame["mask_basis"] == "direct"
    assert frame["force_basis"] == "raw" and frame["force_unit"] == "eV/angstrom"
    assert frame["forces_ev_per_angstrom"][0][0] > 0
    assert frame["forces_ev_per_angstrom"] == [a["force_ev_per_angstrom"] for a in review["atoms"]]
    with pytest.raises(ValueError, match="input_deck_changed"):
        force_validation_frame(record, review, raw + b"\n")
    with pytest.raises(ValueError, match="no_verified_source_mask"):
        force_validation_frame(record, single_point_forces(segment, None), raw)
    with pytest.raises(ValueError, match="unconfirmed_single_point"):
        force_validation_frame(record, dict(review, status="review"), raw)


def test_qe_gaussian_archive_keeps_declared_and_printed_width_on_label(tmp_path):
    header = (
        "     number of k points=     1  Gaussian smearing, width (Ry)=  0.0200\n"
        "                       cart. coord. in units 2pi/alat\n"
        "        k(    1) = (   0.0000000   0.0000000   0.0000000), wk =   2.0000000\n"
    )
    output = _HEADER + header + _RESULTS + "\n     smearing contrib. (-TS)   = -0.02 Ry\n JOB DONE.\n"
    (tmp_path / "scf.pwo").write_text(output)
    source = dict(format="qe_pw_output", path="scf.pwo", source_kind="synthetic",
                  method_ref="qe-pbe", task_ref="test-scf")
    energy = "electronic_free_energy_ev"

    async def run():
        async with _router(tmp_path) as client:
            for name, width, expected in (
                ("compatible", .02004, "compatible_at_printed_precision"),
                ("unknown", None, "unverified"),
                ("wrong", .04, "conflict"),
            ):
                path = tmp_path / f"{name}.pwi"
                settings = "occupations='smearing', smearing='gaussian'"
                if width is not None:
                    settings += f", degauss={width}"
                path.write_text(_INPUT.replace("MODE", "scf").replace("&SYSTEM", "&SYSTEM\n  " + settings))
                db = name + ".db"
                _ok(await _call(client, tmp_path, "ingest", execute=True, store_path=db,
                                segments=[dict(source, input_path=path.name)]))
                frame = _ok(await _call(client, tmp_path, "frame", step=0, store_path=db))
                review = frame["qe_smearing"]
                assert review["input_degauss_ry"] == width and review["stdout"]["width_ry"] == "0.0200"
                assert review["check"] == expected
                assert "potential_ev" not in frame["thermo"] and energy in frame["thermo"]
                label = await _call(client, tmp_path, "label", frame_id="a" * 64, label_step=0,
                                    store_path=db, source_to_label_atom_index=[0, 1], energy_kind=energy)
                if name == "wrong":
                    assert "smearing conflict" in label["result"]["message"]
                else:
                    assert _ok(label)["qe_smearing"] == review

    asyncio.run(run())


def test_scf_replay_checks_printed_points_and_native_pseudo_digests(tmp_path):
    deck = _INPUT.replace("MODE", "scf").replace("gamma", "automatic\n2 1 1 0 0 0")
    inp = tmp_path / "scf.in"
    inp.write_text(deck.replace("&SYSTEM", "&SYSTEM\n ecutwfc=4.5d1, ecutrho=200,"))
    out = tmp_path / "scf.out"
    for label in ("O", "H"):
        (tmp_path / (label + ".upf")).write_text(label)
    checksum = hashlib.md5(b"O", usedforsecurity=False).hexdigest()
    header = _HEADER + f"""     PseudoPot. # 1 for O read from file:
     ./O.upf
     MD5 check sum: {checksum}
     PseudoPot. # 2 for H read from file: H.upf
     number of k points=     2
                       cart. coord. in units 2pi/alat
        k(    1) = (   0.0000000   0.0000000   0.0000000), wk =   1.0000000
        k(    2) = (  -0.5000000   0.0000000   0.0000000), wk =   1.0000000
"""
    out.write_text(header + _RESULTS + "\n JOB DONE.\n")

    async def run():
        async with _router(tmp_path) as client:
            async def check():
                return (await _call(
                    client, tmp_path, "inspect_engine_run", engine="qe", input_path=inp.name,
                    output_path=out.name, log_mode="full", artifacts={"O.upf": "O.upf", "H.upf": "H.upf"},
                ))["result"]

            result = await check()
            assert result["log"]["kpoint_review"]["check"] == "on_grid"
            assert result["log"]["qe_pseudopotential_checks"] == {"O": "matched", "H": "unverified"}
            segment = dict(format="qe_pw_output", path=out.name, input_path=inp.name,
                           source_kind="synthetic", method_ref="qe-pbe", task_ref="test-scf")

            async def replay(db, **kw):
                return _ok(await _call(client, tmp_path, "ingest", execute=True, store_path=db,
                                       segments=[segment], **kw))

            async def frame_label(db):
                frame = _ok(await _call(client, tmp_path, "frame", store_path=db, step=0))
                label = await _call(client, tmp_path, "label", store_path=db, label_step=0,
                                    frame_id="a" * 64, source_to_label_atom_index=[0, 1],
                                    energy_kind="potential_ev")
                return frame, label

            await replay("qe.db")
            frame, label = await frame_label("qe.db")
            assert frame["qe_kpoint_review"] == _ok(label)["qe_kpoint_review"] == result["log"]["kpoint_review"]
            assert _ok(label)["qe_upf_review"] == {"check": "unbound"}
            assert frame["qe_input_cutoffs_ry"] == _ok(label)["qe_input_cutoffs_ry"] == {
                "ecutwfc": 45, "ecutrho": 200,
            }
            # The map is literal declaration -> staged copy, not a search in pseudo_dir.
            staged = tmp_path / "staged-O"
            staged.write_bytes(b"O")
            segment["qe_upf_paths"] = {"O.upf": staged.name, "H.upf": "H.upf"}
            await replay("bound.db")
            bound, candidate = await frame_label("bound.db")
            report = bound["qe_upf_review"]
            assert report["check"] == "unverified"  # H has no native digest
            assert report["by_species"] == result["log"]["qe_pseudopotential_checks"]
            assert _ok(candidate)["qe_upf_review"] == report
            assert _ok(candidate)["artifact_refs"]["qe_upf:O.upf"]["sha256"] == hashlib.sha256(b"O").hexdigest()
            staged.write_bytes(b"another O")
            stale = await _call(client, tmp_path, "label", store_path="bound.db", label_step=0,
                                frame_id="a" * 64, source_to_label_atom_index=[0, 1], energy_kind="potential_ev")
            assert stale["status"] == "blocked"
            await replay("conflict.db")
            conflict, invalid = await frame_label("conflict.db")
            assert conflict["thermo"] == frame["thermo"]
            assert conflict["qe_upf_review"]["by_species"]["O"] == "conflict"
            assert "pseudopotential conflict" in invalid["result"]["message"]
            # The previous, unbound cache does not acquire a dependency on a neighboring file.
            assert _ok((await frame_label("qe.db"))[1])["qe_upf_review"]["check"] == "unbound"
            del segment["qe_upf_paths"]
            for grid, index in (("3 1 1 0 0 0", 2), ("2 1 1 1 0 0", 1)):
                inp.write_text(deck.replace("2 1 1 0 0 0", grid))
                bad = await check()
                assert bad["blockers"] == ["qe_input_output_kpoint_conflict"]
                assert bad["log"]["kpoint_review"]["first_off_grid_1based"] == index
                db = f"wrong{index}.db"
                await replay(db)
                audit = _ok(await _call(client, tmp_path, "inspect", store_path=db))
                review = audit["segments"]["items"][0]["companions"]["pwscf"]["kpoint_review"]
                raw, label = await frame_label(db)
                assert raw["thermo"] == frame["thermo"]
                assert raw["qe_kpoint_review"] == review == bad["log"]["kpoint_review"]
                assert "off_grid" in label["result"]["message"]

            with sqlite3.connect(tmp_path / db) as conn:
                conn.execute("UPDATE segments SET audit=json_remove(audit, '$.companions.pwscf.kpoint_review')")
            conn.close()
            old, label = await frame_label(db)
            assert old["parser_refresh_from_segment"] == 0 and "qe_kpoint_review" not in old
            assert "replace_changed_suffix" in label["result"]["message"]
            segment["expected_last_step"] = 0
            assert (await replay(db, replace_changed_suffix=True))["normalized_source_frames_read"] == 1
            refreshed, label = await frame_label(db)
            assert refreshed["qe_kpoint_review"] == review and "off_grid" in label["result"]["message"]
            out.write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
            await replay("no-table.db")
            frame, label = await frame_label("no-table.db")
            assert frame["qe_kpoint_review"]["check"] == "unverified"
            assert _ok(label)["qe_kpoint_review"] == frame["qe_kpoint_review"]
            out.write_text(header + _RESULTS + "\n JOB DONE.\n")
            out.write_text(out.read_text().replace("points=     2", "points=     3"))
            assert (await check())["log"]["kpoint_review"]["check"] == "unverified"
            (tmp_path / "O.upf").write_text("changed")
            assert (await check())["blockers"] == ["qe_input_output_pseudopotential_digest_conflict"]

    asyncio.run(run())


def test_qe_relax_frame_raw_and_projected_maxima_survive_paging(tmp_path):
    output = _HEADER + _RESULTS.replace("-0.02000000", "-0.00100000") + "\n JOB DONE.\n"
    (tmp_path / "scf.pwo").write_text(output)
    spec = dict(format="qe_pw_output", path="scf.pwo", source_kind="synthetic")

    async def run():
        async with _router(tmp_path) as client:
            for name, flags in [("masked", " 0 1 0"), ("unmarked", "")]:
                inp = tmp_path / f"{name}.in"
                deck = _INPUT.replace("MODE", "relax").replace("O 0.0 0.0 0.0", "O 0.0 0.0 0.0" + flags)
                inp.write_text(deck)
                db = name + ".db"
                _ok(await _call(client, tmp_path, "ingest", store_path=db, execute=True,
                                segments=[spec | dict(input_path=inp.name)]))
                frame = _ok(await _call(client, tmp_path, "frame", store_path=db,
                                        step=0, atom_limit=1))
                assert frame["next_atom_offset"] == 1
                raw, = frame["forces_ev_per_angstrom"]
                assert raw[0] > 0
                review = frame["qe_relax_force_review"]
                assert review["raw_max"]["norm_ev_per_angstrom"] == pytest.approx(np.linalg.norm(raw))
                if not flags:
                    assert review["reason"] == "no_explicit_input_if_pos"
                    assert "projected_max" not in review and "fully_free_max" not in review
                    continue
                assert review["if_pos"] == [[0, 1, 0]]
                assert review["projected_forces_ev_per_angstrom"] == [[0, raw[1], 0]]
                assert review["partially_free_atoms"] == review["fully_free_atoms"] == 1
                assert review["fully_free_max"]["atom_index"] == 1
                assert review["projected_max"] == dict(atom_index=0, norm_ev_per_angstrom=raw[1])
                assert review["fully_free_max"]["norm_ev_per_angstrom"] < raw[1]

    asyncio.run(run())


def test_single_point_conversion_receipts_are_parser_specific(tmp_path):
    from ase import units
    from packages.chem_compute_md.tests.test_aimd_mcp import _cp2k, _segment

    (tmp_path / "label.pwo").write_text(_HEADER + _RESULTS.replace("-21.2", "-5.1") + "\n JOB DONE.\n")
    (tmp_path / "label.pwi").write_text(_INPUT.replace("MODE", "scf"))
    qe = dict(format="qe_pw_output", path="label.pwo", input_path="label.pwi",
              source_kind="synthetic", task_ref="qe-single", method_ref="qe-pbe")
    xyz = tmp_path / "pos.xyz"
    _cp2k(xyz, [0])
    (tmp_path / "cp.out").write_text(
        " GLOBAL| Run type ENERGY_FORCE\n *** SCF run converged in 8 steps ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n"
        " ATOMIC FORCES in [a.u.]\n 1 1 H 0.01 0 0\n SUM OF ATOMIC FORCES\n"
    )
    cp = _segment(xyz, last=0, log_path="cp.out")

    async def run():
        async with _router(tmp_path) as client:
            for name, spec, energy, atom_map in [
                ("qe", qe, -5.1, [0, 1]), ("cp", cp, -2, [0])
            ]:
                store = dict(store_path=f"{name}.db")
                _ok(await _call(client, tmp_path, "ingest", **store, execute=True, segments=[spec]))
                frame = _ok(await _call(client, tmp_path, "frame", **store, step=0))
                label = _ok(await _call(
                    client, tmp_path, "label", **store, frame_id="a"*64, label_step=0,
                    source_to_label_atom_index=atom_map, energy_kind="potential_ev", detail="full",
                ))
                proof = label["unit_conversion"]
                assert proof == frame["unit_conversion"]
                assert proof["ase_version"] == ase.__version__
                assert proof["force_source"] == label["force_source"]
                assert label["energy_ev"] == pytest.approx(energy * proof["energy_to_ev"], abs=1e-12)
                force = label["forces_ev_per_angstrom"][0][0]
                assert force == pytest.approx(0.01 * proof["force_to_ev_per_angstrom"], abs=1e-14)
                if name == "qe":
                    assert proof["energy_unit"] == "Ry" and proof["force_unit"] == "Ry/bohr"
                    assert proof["energy_to_ev"] == create_units("2006").Ry
                    # ASE default constants are not the ones used by its Espresso reader.
                    error = abs(label["energy_ev"] - energy * units.Ry)
                    assert error == pytest.approx(5.505e-6, abs=1e-9)
                else:
                    assert proof["energy_unit"] == "hartree"
                    assert proof["force_unit"] == "hartree/bohr"
                    assert proof["energy_to_ev"] == units.Hartree

    asyncio.run(run())


def test_step_limited_cp2k_geometry_can_receive_a_new_qe_label(tmp_path):
    bohr = create_units("2006").Bohr
    (tmp_path / "geo.xyz").write_text(
        f"2\ni=0, E=-2\nO 0 0 0\nH {2*bohr} 0 0\n2\ni=1, E=-3\nO 0 0 0\nH {3*bohr} 0 0\n"
    )
    (tmp_path / "geo.out").write_text(
        " GLOBAL| Run type GEO_OPT\n OPTIMIZATION STEP: 0\n *** SCF run converged ***\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -2\n OPTIMIZATION STEP: 1\n"
        " ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] -3\n"
        " *** MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED ***\n PROGRAM ENDED AT 00:00\n"
    )
    source = dict(format="cp2k_xyz", path="geo.xyz", log_path="geo.out",
                  fixed_cell_angstrom=(np.eye(3)*10*bohr).tolist(), source_kind="synthetic",
                  task_ref="cp-opt", method_ref="cp")

    async def run():
        async with _router(tmp_path) as client:
            async def call(op, store="geo.db", **args):
                return await _call(client, tmp_path, op, store_path=store, **args)

            _ok(await call("ingest", execute=True, segments=[source]))
            selected = _ok(await call("select", execute=True, destination="qe",
                                      options=dict(static_steps=[1], static_geometry_format="qe")))
            [frame] = selected["frames"]
            assert frame["source_optimization_termination"] == "step_limit"
            assert frame["source_scf"] == "unknown"
            cards = (tmp_path / "qe" / frame["static_geometry"]["filename"]).read_text()
            deck = _INPUT.replace("MODE", "scf").split("CELL_PARAMETERS")[0]+cards+"K_POINTS gamma\n"
            stdout = _HEADER + _RESULTS + "\n JOB DONE.\n"

            async def ingest(name, inp, log):
                spec = dict(format="qe_pw_output", path=name+".pwo", input_path=name+".pwi",
                            source_kind="synthetic", method_ref="qe", task_ref=name)
                (tmp_path / spec["path"]).write_text(log)
                (tmp_path / spec["input_path"]).write_text(inp)
                return await call("ingest", name+".db", execute=True, segments=[spec])

            async def bind(name, order=(0, 1), **args):
                label = dict(label_store_path=name+".db", frame_id=frame["frame_id"], label_step=0,
                             source_to_label_atom_index=list(order))
                return await call("bind", selection_manifest_path="qe/manifest.json",
                                  selection_manifest_sha256=selected["manifest_sha256"], method_ref="qe",
                                  energy_kind="potential_ev", labels=[label], **args)

            _ok(await ingest("ok", deck, stdout))
            [accepted] = _ok(await bind("ok", execute=True, destination="bound"))["accepted"]
            assert accepted["source_scf"] == "unknown" and accepted["label_scf"] == "converged"
            assert accepted["max_geometry_error_angstrom"] < 1e-12
            swapped = (await bind("ok", (1, 0)))["result"]["rejected"][0]
            assert "source atom 0 (O) maps to label atom 1 (H)" in swapped["reason"]
            unit = await ingest("unit", deck.replace("POSITIONS angstrom", "POSITIONS bohr"), stdout)
            assert "ATOMIC_POSITIONS units" in unit["result"]["error"]["message"]
            _ok(await ingest("moved", deck.replace(format(3*bohr, ".17g"), str(4*bohr)),
                             stdout.replace("0.3000000", "0.4000000")))
            moved = (await bind("moved"))["result"]["rejected"][0]
            assert "source atom 1" in moved["reason"] and "angstrom" in moved["reason"]
            assert moved["candidate_scf"] == "converged"
            _ok(await ingest("failed", deck, stdout.replace("convergence has been achieved in  8 iterations",
                                                            "convergence NOT achieved after 100 iterations: stopping")))
            failed = (await bind("failed"))["result"]["rejected"][0]
            assert failed["source_scf"] == "unknown" and failed["candidate_scf"] == "failed"

    asyncio.run(run())


def test_qe_binding_after_reimport_checks_the_selected_cp2k_restart_prefix(tmp_path):
    import json

    bohr = create_units("2006").Bohr

    def segment(name, offset, stop):
        xyz = ""
        log = " GLOBAL| Run type GEO_OPT\n"
        for i in range(2):
            energy = (-2, -3, -2.9)[i+offset]
            xyz += f"2\ni={i}, E={energy}\nO 0 0 0\nH {(1+i+offset)*bohr} 0 0\n"
            log += (f" OPTIMIZATION STEP: {i}\n *** SCF run converged ***\n"
                    f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] {energy}\n")
        (tmp_path / (name+".xyz")).write_text(xyz)
        (tmp_path / (name+".out")).write_text(log + f" *** {stop} ***\n PROGRAM ENDED AT 00:00\n")
        return dict(format="cp2k_xyz", path=name+".xyz", log_path=name+".out",
                    fixed_cell_angstrom=(np.eye(3)*10*bohr).tolist(), source_kind="synthetic",
                    trajectory_id="test", task_ref=name, method_ref="cp", step_offset=offset)

    async def run():
        async with _router(tmp_path) as client:
            async def call(op, store, **args):
                return await _call(client, tmp_path, op, store_path=store+".db", **args)

            report = _ok(await call("ingest", "original", execute=True, segments=[
                segment("first", 0, "MAXIMUM NUMBER OF OPTIMIZATION STEPS REACHED"),
                segment("second", 1, "GEOMETRY OPTIMIZATION COMPLETED"),
            ]))
            selected = _ok(await call("select", "original", execute=True, destination="qe",
                                      options=dict(static_steps=[report["last_step"]], static_geometry_format="qe")))
            manifest = json.loads((tmp_path / selected["manifest_path"]).read_text())
            [frame] = manifest["frames"]
            assert frame["step"] == 2 and frame["source"]["native_step"] == 1
            cards = (tmp_path / "qe" / frame["static_geometry"]["filename"]).read_text()
            (tmp_path / "qe.in").write_text(
                _INPUT.replace("MODE", "scf").split("CELL_PARAMETERS")[0]+cards+"K_POINTS gamma\n"
            )
            (tmp_path / "qe.out").write_text(_HEADER + _RESULTS + "\n JOB DONE.\n")
            _ok(await call("ingest", "qe", execute=True, segments=[dict(
                format="qe_pw_output", path="qe.out", input_path="qe.in", task_ref="qe-label",
                method_ref="qe", source_kind="synthetic",
            )]))
            args = dict(selection_manifest_path=selected["manifest_path"],
                        selection_manifest_sha256=selected["manifest_sha256"], method_ref="qe",
                        energy_kind="potential_ev", labels=[dict(frame_id=frame["frame_id"],
                        label_store_path="qe.db", label_step=0, source_to_label_atom_index=[0, 1])])
            sources = [item["source"] for item in manifest["source_segments"]]
            _ok(await call("ingest", "restored", execute=True, segments=sources))
            [label] = _ok(await call("bind", "restored", **args))["accepted"]
            assert label["frame_id"] == frame["frame_id"] and label["label_scf"] == "converged"
            # Same paths, same geometries and step numbers, different archived bytes.
            for name in ("first", "second"):
                path = tmp_path / (name+".xyz")
                original = path.read_text()
                path.write_text(original.replace("O 0", "O  0"))
                _ok(await call("ingest", name, execute=True, segments=sources))
                blocked = await call("bind", name, **args)
                assert blocked["status"] == "blocked"
                expected = "CP2K optimization source segment 0" if name == "first" else "frame_does_not_match_store"
                assert expected in blocked["result"]["message"]
                path.write_text(original)

    asyncio.run(run())
