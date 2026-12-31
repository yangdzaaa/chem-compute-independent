import csv
import hashlib
import io
import json

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server
from test_electronic_adsorption import inputs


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
