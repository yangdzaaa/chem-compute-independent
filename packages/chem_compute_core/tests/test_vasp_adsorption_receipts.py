import csv
import hashlib
import io
import json

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_electronic_adsorption import inputs, xml


def test_task_receipt_controls_site_energy_even_after_cache_hit(tmp_path):
    args = inputs(tmp_path)
    args["dos_batch"]["persistent_cache"] = True
    args["dataset"]["incremental"] = True
    sample = args["dos_batch"]["samples"][0]
    path = tmp_path / sample["path"]
    receipt = tmp_path / "receipt.json"
    ref = sample["evidence"]["receipt"] = {"path": receipt.name}

    with start_mcp_server(
        "compute",
        env_overrides={
            "CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path),
            "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
        },
    ) as server:
        initialize_mcp(server)
        for i, (task, problem) in enumerate(
            [
                ("task1", None),
                ("different", "task_id_conflict"),
                (None, "missing_task_id"),
                ("task1", "digest_mismatch"),
                ("task1", None),
            ],
            2,
        ):
            receipt.write_text(
                json.dumps(
                    dict(
                        artifact_receipt_id="r",
                        uri=str(path),
                        sha256=sample["source_sha256"],
                        byte_size=path.stat().st_size,
                        media_type="application/xml",
                        artifact_role="output",
                        producer_ref="p",
                        metadata={"task_id": task} if task else {},
                    )
                )
            )
            ref["sha256"] = (
                "0" * 64
                if problem == "digest_mismatch"
                else hashlib.sha256(receipt.read_bytes()).hexdigest()
            )
            reply = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args),
                i,
            )
            assert reply.get("result"), reply.get("error")
            assert "adsorption_study" in reply["result"], reply["result"]
            study = reply["result"]["adsorption_study"]
            table = list(csv.DictReader(io.StringIO(study["observations_csv"])))
            assert [float(r["delta_e_ev"]) for r in table[1:]] == [-2, -3, -4]
            assert [float(table[0][k]) for k in ("adsorbed_ev", "clean_ev", "isolated_ev")] == [
                -13,
                -10,
                -2,
            ]
            if problem:
                assert table[0]["delta_e_ev"] == ""
                assert table[0]["reason"] == "adsorbed_receipt:" + problem
                assert study["summary"]["valid_energies"] == 3
                assert study["associations"][0]["samples"] == ["2", "3", "4"]
                assert not study["ml_handoff"]["labels"]
            else:
                assert float(table[0]["delta_e_ev"]) == -1
                assert study["summary"]["valid_energies"] == 4
                assert len(study["ml_handoff"]["labels"]) == 4


def site_cases(root):
    args = inputs(root)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    def pos(h):
        return f"test\n1\n4 0 0\n0 4 0\n0 0 4\nFe Co H\n1 1 1\nDirect\n0 0 0\n.5 0 0\n{h}\n"

    def frame(path, symbols, energy, density, h=""):
        path.write_text(
            xml(symbols, energy, density).replace(
                "<v>.5 .5 .5</v>" * (len(symbols) - 1),
                "<v>.5 0 0</v>" + (f"<v>{h}</v>" if h else ""),
            )
        )
        return digest(path)

    clean = root / "slab.xml"
    sha = frame(clean, ["Fe", "Co"], -10, 1)
    for i, (sample, h, j) in enumerate(
        zip(
            args["dos_batch"]["samples"],
            ["0 0 .25", ".5 0 .25", ".5 0 .25", "0 0 .75"],
            [0, 0.5, 0, 0],
            strict=True,
        ),
        1,
    ):
        initial = root / f"start-{i}.pos"
        initial.write_text(pos(f"{j} 0 .25"))
        final = root / sample["evidence"]["structure"]["path"]
        final.write_text(pos(h))
        sample["evidence"]["structure"]["sha256"] = digest(final)
        sample["source_sha256"] = frame(root / sample["path"], ["Fe", "Co", "H"], -12 - i, i, h)
        spec = args["dataset"]["files"][str(i)]
        spec["adsorption"].update(parent_id="p", substrate_id="s", atoms=[3])
        spec["energy"].update(
            clean=dict(id="clean", path=clean.name, source_sha256=sha),
            material_id="FeCo",
            configuration_id=f"top-{j}",
            rotation_group=f"rot-{j}",
        )
        spec["energy"]["endpoint"] = {
            "initial": {"path": initial.name, "sha256": digest(initial)},
            "periodic_boundary_flags": [True, True, False],
            "surface_contact": {"max_distance_angstrom": 1.4},
        }
    return args


def test_original_site_energy_table_uses_initial_and_xml_matched_final(tmp_path):
    args = site_cases(tmp_path)
    with start_mcp_server(
        "compute", env_overrides={"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path)}
    ) as server:
        initialize_mcp(server)

        def compare(request_id):
            reply = call_mcp_tool(
                server,
                "chem_compute_call_tool",
                dict(server="electronic-post", tool="sumo_band_dos_render", arguments=args),
                request_id,
            )
            assert reply.get("result"), reply.get("error")
            study = reply["result"]["adsorption_study"]
            return study, list(csv.DictReader(io.StringIO(study["observations_csv"])))

        study, table = compare(2)
        assert [r["delta_e_ev"] for r in table] == ["-1.0", "-2.0", "", ""], [
            r["reason"] for r in table
        ]
        assert [r["contact_state"] for r in table] == [
            "retained",
            "retained",
            "coordination_migration",
            "desorbed",
        ]
        assert study["summary"]["valid_energies"] == 2
        assert [float(r["adsorbed_ev"]) for r in table] == [-13, -14, -15, -16]
        assert study["observations"][2]["endpoint_identity"]["events"] == ["site_migration"]
        for i, row in enumerate(table, 1):
            assert (
                row["initial_sha256"]
                == hashlib.sha256((tmp_path / f"start-{i}.pos").read_bytes()).hexdigest()
            )
            assert (
                row["final_sha256"]
                == hashlib.sha256((tmp_path / f"{i}.pos").read_bytes()).hexdigest()
            )

        # A stale initial POSCAR must not restore a valid original-site label.
        (tmp_path / "start-1.pos").write_bytes((tmp_path / "start-2.pos").read_bytes())
        file2 = args["dataset"]["files"]["2"]
        file2["energy"]["endpoint"]["periodic_boundary_flags"] = [True, True, True]
        study, table = compare(3)
        assert table[0]["reason"] == "endpoint_structure_digest_mismatch"
        assert table[1]["reason"] == "surface_contact_requires_two_periodic_axes"
        assert study["summary"]["valid_energies"] == 0
