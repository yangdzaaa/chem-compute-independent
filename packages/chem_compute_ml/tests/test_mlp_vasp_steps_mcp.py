"""Synthetic mixed-outcome ionic history, through compute stdio and the ordinary MLP dataset."""

import hashlib
from pathlib import Path

import pytest
from ase import units
from chem_compute_core.runtime_support import JsonDict
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_ml.tests.test_acquisition_continuation import (
    workflow as workflow,
)
from packages.chem_compute_ml.tests.test_acquisition_round_budget import Invoke


def _files(root: Path) -> tuple[Path, Path]:
    xml = root / "vasprun.xml"
    log = root / "OUTCAR"
    records = [
        '<modeling><atominfo><array name="atoms"><set><rc><c>Cl</c></rc><rc><c>Na</c></rc></set></array></atominfo>'
        '<incar><i name="IBRION">2</i><i name="NELM">2</i><i name="EDIFF">1e-5</i><i name="PSTRESS">10</i></incar>'
    ]
    steps = []
    for i in range(1, 6):
        a = 6 + i
        correction = 10 * .1 * units.GPa * a * 6 * 8
        forces = '' if i == 3 else f'<varray name="forces"><v>{i} 0 0</v><v>0 {-i} 0</v></varray>'
        previous = '<scstep><energy><i name="e_fr_energy">0</i></energy></scstep>' if i == 2 else ""
        records.append(f"""<calculation>
<energy><i name="e_fr_energy">{-i + correction}</i></energy>
{previous}<scstep><energy><i name="e_fr_energy">{-i}</i></energy></scstep>
<structure><crystal><varray name="basis"><v>{a} 0 0</v><v>0 6 0</v><v>0 0 8</v></varray></crystal>
<varray name="positions"><v>0 0 0</v><v>.5 {i/10} 0</v></varray></structure>
{forces}<varray name="stress"><v>10 1 2</v><v>1 20 3</v><v>2 3 30</v></varray>
</calculation>""")
        marker = "" if i in (2, 5) else "aborting loop because EDIFF is reached\n"
        steps.append(f"Iteration {i}(1)\n{marker}free energy TOTEN = {-i}\n")
    xml.write_text("".join(records)+"</modeling>")
    log.write_text("".join(steps))
    return xml, log


def test_mixed_vasp_steps_revise_same_source_and_export(
    workflow: tuple[Path, Invoke, Invoke, Invoke],
) -> None:
    root, ml, _, route = workflow
    output = root / "ionic"
    output.mkdir()
    xml, log = _files(output)
    request = skill_example(
        "chem-ml-real-compute-runbook", "ml_train_evaluate_predictions", case="vasp-trajectory-labels",
    )["request"]

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def dataset(body: JsonDict) -> JsonDict:
        inspect = body["operation"] == "inspect"
        args = dict(project_root=str(root), artifact_read_root=str(output), request=body)
        if not inspect:
            args["output_dir"] = str(output)
        return route(dict(server="ml-train", tool="mlp_read_receipt" if inspect else "ml_train_mlp", arguments=args))

    request.update(xml_path=str(xml), xml_sha256=sha(xml), outcar_path=str(log), outcar_sha256=sha(log))
    result = ml(request)
    assert "receipt" in result and not result["training_executed"], str(result)[:450]
    report = result["receipt"]
    assert report["accepted"] == 2
    assert [r.get("reason") for r in report["steps"]] == [
        None, "scf_failed", "missing_raw_forces", None, "scf_unconfirmed", "step_unavailable",
    ]
    revision = report["revision_request"]
    stored = dataset(revision)
    assert "receipt" in stored and not stored["execution_performed"], str(stored)[:500]
    assert dataset(revision)["reused"]
    items = dataset(dict(operation="inspect", receipt=stored["receipt"], section="dataset_export",
                         dataset_split="train"))["value"]["items"]
    assert len(items) == 2
    for item in items:
        row = item["frame"]
        src = row["source"]
        step = src["source_frame_index"] + 1
        assert step in (1, 4)
        assert src["source_sha256"] == sha(xml) and src["upstream_log_sha256"] == sha(log)
        assert src["energy_kind"] == "free_energy" and src["upstream_energy_kind"] == "electronic_free_energy_ev"
        assert src["origin_trajectory_ref"] == request["task_ref"]
        assert row["geometry"]["species"] == row["force_species"] == ["Cl", "Na"]
        assert row["geometry"]["positions_angstrom"][1] == pytest.approx([(step+6)/2, .6*step, 0])
        assert row["geometry"]["cell_angstrom"][0][0] == step+6
        assert row["energy_unit"] == "eV" and row["energy"] == pytest.approx(-step)
        assert row["force_unit"] == "eV/angstrom" and row["forces"] == [[step, 0, 0], [0, -step, 0]]
        assert row["stress"] == pytest.approx([-x*.1*units.GPa for x in [10, 20, 30, 3, 2, 1]])
    assert ml(dict(request, steps=[2, 5]))["receipt"]["revision_request"] is None
    # Separately selecting another step cannot bypass source-level isolation.
    first = dataset(ml(dict(request, steps=[1]))["receipt"]["revision_request"])
    enlarged = dataset(dict(revision, previous=first["receipt"]))
    assert enlarged["checked_labels"] == enlarged["duplicate_labels"] == 1
    delta = dataset(dict(operation="inspect", receipt=enlarged["receipt"], compare_dataset=first["receipt"],
                         section="dataset_diff", dataset_split="train"))["value"]["page_selections"]["added"]
    (added,) = dataset(delta["export_request"])["value"]["items"]
    assert added["frame"]["source"]["source_frame_index"] == 3
    assert added["label_sha256"] == next(item["label_sha256"] for item in items if item["frame_id"] == added["frame_id"])
    other = ml(dict(request, steps=[4], split="test", parent_id="other", trajectory_id="other",
                    task_ref="other"))["receipt"]["revision_request"]
    assert "cross_split_source" in dataset(dict(other, previous=first["receipt"]))["code"]
    log.write_text(log.read_text().replace("TOTEN = -4", "TOTEN = -7"))
    assert "digest_mismatch" in ml(request)["message"]
    assert "companion_energy_conflict" in ml(dict(request, outcar_sha256=sha(log)))["message"]
    _files(output)
    # The final SCF energy still matches the OUTCAR but the ionic-step
    # value differs even after removing the external-pressure term.
    raw = xml.read_text()
    prefix_tag = '<calculation>\n<energy><i name="e_fr_energy">'
    start = raw.index(prefix_tag) + len(prefix_tag)
    xml.write_text(raw[:start] + "-444" + raw[raw.index("</i>", start):])
    review = ml(dict(request, xml_sha256=sha(xml), steps=[1, 4]))["receipt"]
    mismatch = review["steps"][0]
    assert mismatch["reason"] == "electronic_free_energy_needs_reconciliation"
    assert mismatch["scf"] == "converged" and mismatch["vasp_scf_free_energy_ev"] == -1
    assert mismatch["electronic_free_energy_ev"] == pytest.approx(-444 - 10*.1*units.GPa*7*6*8)
    (survivor,) = review["revision_request"]["frames"]["inline"]
    assert survivor["source"]["source_frame_index"] == 3
    pv = 10*.1*units.GPa*7*6*8
    corrected = -1.125
    xml.write_text(raw[:start] + str(corrected + pv) + raw[raw.index("</i>", start):])
    check = dict(request, xml_sha256=sha(xml), steps=[1, 4])
    osz = output / "OSZICAR"

    def inspect(text: str, path: Path = osz) -> JsonDict:
        path.write_text(text)
        return ml(dict(check, oszicar=dict(path=str(path), sha256=sha(path))))

    lines = "".join(f" {i} F= {-i} E0= {-i}.1\n" for i in range(2, 6))
    proof = f" 1 F= {corrected} E0= -1.20\n" + lines
    checked = inspect(proof)
    assert "receipt" in checked, str(checked)[:300]
    first_step = checked["receipt"]["steps"][0]
    assert first_step["electronic_minus_scf_ev"] == pytest.approx(-.125)
    assert first_step["pv_ev"] == pytest.approx(pv) and first_step["corrected_energy_matches_f"]
    frame = checked["receipt"]["revision_request"]["frames"]["inline"][0]
    assert frame["energy"] == pytest.approx(corrected)
    assert frame["source"]["upstream_oszicar_sha256"] == sha(osz)
    # E0, uncorrected PV-inclusive F, wrong directory and a restarted history are not confirmation.
    for other in (-1, corrected + pv):
        unresolved = inspect(f" 1 F= {other} E0= {corrected}\n" + lines)["receipt"]
        assert unresolved["steps"][0]["energy_review_required"] and unresolved["accepted"] == 1
    other_run = output / "other"
    other_run.mkdir()
    assert "same_run_directory" in inspect(proof, other_run/"OSZICAR")["message"]
    assert "energy_channel_conflict" in inspect(proof.replace("2 F= -2", "2 F= -9"))["message"]
    for broken in (proof + proof, proof.rstrip(), proof + " 6 F= "):
        assert "restart_or_incomplete" in inspect(broken)["message"]
    _files(output)
    xml.write_text(xml.read_text().replace("</modeling>", "<calculation>"))
    prefix = dict(request, xml_sha256=sha(xml))
    assert "invalid_or_truncated_xml" in ml(prefix)["message"]
    partial = ml(dict(prefix, accept_complete_prefix=True))["receipt"]
    assert partial["incomplete_tail"] and partial["accepted"] == 2
