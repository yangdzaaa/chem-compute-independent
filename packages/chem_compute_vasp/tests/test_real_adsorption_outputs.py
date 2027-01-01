from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import pytest
from chem_compute_core.contracts import (
    CanonicalExecutionContext,
    DomainRef,
    RunHandle,
)

from chem_compute_vasp import (
    VaspRealAdsorptionAnalysisRequest,
    VaspRealOutputDirectoryRequest,
    analyze_vasp_real_adsorption_outputs,
    parse_vasp_real_output_directory,
)

FIXTURE_DIRECTORY = Path(__file__).parent / "fixtures"


def _write_run(
    root: Path, label: str, energy: float, *, converged: bool = True, atoms=(0, 1, 2)
) -> Path:
    run_dir = root / label
    run_dir.mkdir()
    outcar = (FIXTURE_DIRECTORY / "outcar_minimal_converged.txt").read_text(encoding="utf-8")
    vasprun = (FIXTURE_DIRECTORY / "vasprun_minimal_converged.xml").read_text(encoding="utf-8")
    poscar = (FIXTURE_DIRECTORY / "contcar_minimal_converged.txt").read_text(encoding="utf-8").splitlines()
    species = poscar[5].split()
    poscar[5] = " ".join(species[index] for index in atoms)
    poscar[6] = " ".join("1" for _ in atoms)
    geometry = "\n".join(poscar[:9] + [poscar[9 + index] for index in atoms]) + "\n"
    outcar_lines = outcar.splitlines()
    force_lines = [*outcar_lines[3:5], "    3      0.75000      0.75000      0.75000      0.00000      0.00000      0.00000"]
    selected_force_lines = [
        f"{number:5d}{force_lines[index][5:]}" for number, index in enumerate(atoms, start=1)
    ]
    outcar = "\n".join(outcar_lines[:3] + selected_force_lines + outcar_lines[5:]) + "\n"
    xml = ElementTree.fromstring(vasprun)
    forces = xml.find("./calculation/varray[@name='forces']")
    assert forces is not None
    for index, row in enumerate(list(forces)):
        if index not in atoms:
            forces.remove(row)
    vasprun = ElementTree.tostring(xml, encoding="unicode")
    outcar = outcar.replace("-12.34560000", f"{energy:.8f}")
    vasprun = vasprun.replace("-12.34560000", f"{energy:.8f}")
    if not converged:
        outcar = outcar.replace(
            " reached required accuracy - stopping structural energy minimisation", ""
        )
    (run_dir / "OUTCAR").write_text(outcar, encoding="utf-8")
    (run_dir / "vasprun.xml").write_text(vasprun, encoding="utf-8")
    (run_dir / "POSCAR").write_text(geometry, encoding="utf-8")
    (run_dir / "CONTCAR").write_text(geometry, encoding="utf-8")
    return run_dir


def _sync_force_positions(directory: Path):
    """Changing a test cell or atom order also changes its Cartesian force table."""
    from ase.io import read

    path = directory / "OUTCAR"
    lines = path.read_text().splitlines()
    for index, position in enumerate(read(directory / "CONTCAR", format="vasp").positions, 3):
        fields = lines[index].split()
        lines[index] = " ".join([fields[0], *map(str, position), *fields[-3:]])
    path.write_text("\n".join(lines) + "\n")


def _parse_run(root: Path, label: str, energy: float, *, converged: bool = True, atoms=(0, 1, 2)):
    run_dir = _write_run(root, label, energy, converged=converged, atoms=atoms)
    return _parse_directory(run_dir, label, atom_count=len(atoms))


def test_tilted_output_uses_last_lattice_and_complete_forces(tmp_path):
    run = _write_run(tmp_path, "deflected", -5.0)
    for name in ("POSCAR", "CONTCAR"):
        path = run / name
        text = path.read_text().replace("3.000000 0.000000 0.000000", "3.000000 3.000000 0.000000")
        path.write_text(text.replace("T T F", "T F F").replace("T T T", "F F F"))
    key = "outcar_active_max_force_ev_per_ang"
    summary = _parse_directory(run, "deflected").parsed_result.data["force_summary"]
    assert summary[key] == pytest.approx(0.01 / 2**0.5)
    outcar = run / "OUTCAR"
    outcar.write_text("direct lattice vectors reciprocal lattice vectors\n"
                      "0 1 0\n-1 0 0\n0 0 1\n" + outcar.read_text())
    assert _parse_directory(run, "deflected").parsed_result.data["force_summary"][key] == 0.02


def _parse_directory(run_dir: Path, label: str, *, atom_count: int = 3):
    contcar_hash = sha256((run_dir / "CONTCAR").read_bytes()).hexdigest()
    poscar_hash = sha256((run_dir / "POSCAR").read_bytes()).hexdigest()
    return parse_vasp_real_output_directory(
        VaspRealOutputDirectoryRequest(
            task_id=f"task.vasp.real.{label}",
            run_label=label,
            output_directory=str(run_dir),
            expected_contcar_sha256=contcar_hash,
            expected_poscar_sha256=poscar_hash,
            expected_atom_count=atom_count,
            execution_evidence_ref=f"execution.{label}",
        )
    )


def _analysis_request(root: Path):
    return VaspRealAdsorptionAnalysisRequest(
        task_id="task.vasp.adsorption.real",
        clean_slab=_parse_run(root, "clean_slab", -10.0, atoms=(0,)),
        isolated_adsorbate=_parse_run(root, "isolated_adsorbate", -1.5, atoms=(1, 2)),
        slab_adsorbate=_parse_run(root, "slab_adsorbate", -12.3456),
        reference_state_ref="reference.vasp.adsorbate",
        method_profile_ref="vasp.pbe-slab.v1",
        structure_package_ref="structure.package.slab-adsorption",
        vacuum_angstrom=15.0,
        vacuum_minimum_angstrom=12.0,
        coverage_known=True,
        kpoint_density_ok=True,
    )


def test_real_output_parser_and_adsorption_analysis_pass(tmp_path: Path) -> None:
    request = _analysis_request(tmp_path)

    for package in (request.clean_slab, request.isolated_adsorbate, request.slab_adsorbate):
        assert package.parser_quality_gate.status.value == "pass"
        assert package.parser_receipt is not None
        assert package.evidence_record is not None

    result = analyze_vasp_real_adsorption_outputs(request)

    assert result.qualification_gate.status.value == "pass"
    assert result.report["adsorption_energy_ev"] == pytest.approx(-0.8456)
    assert result.report["evidence_level"] == "remote_receipt"
    assert result.report["claim_eligibility_ceiling"] == "engineering_validation"
    assert result.publication_ready is False
    assert result.evidence_record is not None


def test_adsorption_threshold_and_identity_bound_to_directory_inputs(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "tools" / "mcp"))
    monkeypatch.syspath_prepend(str(root / "packages" / "chem_compute_core" / "tests"))
    from _mcp_test_helpers import skill_example
    from servers.vasp_qualification import vasp_real_adsorption_qualify

    request = _analysis_request(tmp_path)
    args = skill_example("chem-vasp-real-compute-runbook", "vasp_real_adsorption_qualify", case="three_runs")["arguments"]
    for label in ("clean_slab", "isolated_adsorbate", "slab_adsorbate"):
        folder = Path(getattr(request, label).output_directory)
        args[label].update(
            output_directory=str(folder),
            expected_contcar_sha256=sha256((folder / "CONTCAR").read_bytes()).hexdigest(),
            expected_poscar_sha256=sha256((folder / "POSCAR").read_bytes()).hexdigest(),
        )
    assert vasp_real_adsorption_qualify(args)["status"] == "PASS"
    args.pop("force_threshold_ev_per_ang")
    assert vasp_real_adsorption_qualify(args)["status"] == "PASS"
    for threshold in (0, -1, float("inf")):
        invalid = vasp_real_adsorption_qualify(dict(args, force_threshold_ev_per_ang=threshold))
        assert invalid["status"] == "BLOCK" and "report" not in invalid
    tight = vasp_real_adsorption_qualify(dict(args, force_threshold_ev_per_ang=0.01))
    assert tight["status"] == "BLOCKED"
    assert tight["report"]["force_threshold_ev_per_ang"] == 0.01
    assert "slab_adsorbate:max_force_above_threshold" in tight["report"]["blockers"]
    args["isolated_adsorbate"]["expected_poscar_sha256"] = "0" * 64
    changed = vasp_real_adsorption_qualify(args)
    assert "isolated_adsorbate:poscar_hash_mismatch" in changed["report"]["blockers"]
    assert changed["report"]["adsorption_energy_ev"] is None


def test_adsorption_report_never_returns_nonfinite_energy(tmp_path):
    request = _analysis_request(tmp_path)
    request.clean_slab.parsed_result.data["energy_summary"]["selected_total_energy_ev"] = float("inf")
    result = analyze_vasp_real_adsorption_outputs(request)
    assert "adsorption_energy_inputs_incomplete" in result.qualification_gate.blockers
    assert result.report["adsorption_energy_ev"] is None
    assert result.report["energy_terms_ev"]["clean_slab"] is None


def test_adsorption_force_threshold_uses_only_active_components(tmp_path: Path) -> None:
    request = _analysis_request(tmp_path)
    run_dir = Path(request.slab_adsorbate.output_directory)
    outcar_path = run_dir / "OUTCAR"
    outcar = outcar_path.read_text(encoding="utf-8").replace(
        "    3      0.75000      0.75000      0.75000      0.00000      0.00000      0.00000\n",
        "    3      0.75000      0.75000      0.75000      0.30000      0.00000      0.00000\n",
    )
    outcar_path.write_text(outcar, encoding="utf-8")
    package = _parse_directory(run_dir, "slab_adsorbate")

    result = analyze_vasp_real_adsorption_outputs(request.model_copy(update={"slab_adsorbate": package}))

    assert package.parsed_result.data["force_summary"]["outcar_max_force_ev_per_ang"] == pytest.approx(0.3)
    assert result.report["force_values_ev_per_ang"]["slab_adsorbate"] == pytest.approx(0.02236068)
    assert result.qualification_gate.status.value == "pass"


def test_adsorption_blocks_wrong_reference_composition_even_with_verified_hashes(tmp_path: Path) -> None:
    request = _analysis_request(tmp_path)
    run_dir = Path(request.isolated_adsorbate.output_directory)
    for filename in ("POSCAR", "CONTCAR"):
        path = run_dir / filename
        path.write_text(path.read_text(encoding="utf-8").replace("\nC O\n", "\nN O\n"), encoding="utf-8")
    wrong_reference = _parse_directory(run_dir, "isolated_adsorbate", atom_count=2)
    assert wrong_reference.parser_quality_gate.status.value == "pass"

    result = analyze_vasp_real_adsorption_outputs(request.model_copy(update={"isolated_adsorbate": wrong_reference}))

    assert result.qualification_gate.blockers == ["adsorption_reference_composition_mismatch"]
    assert result.qualification_gate.status.value == "blocked"
    assert result.report["adsorption_energy_ev"] is None


def test_real_output_parser_blocks_missing_required_file(tmp_path: Path) -> None:
    package = _parse_run(tmp_path, "clean_slab", -10.0)
    (Path(package.output_directory) / "vasprun.xml").unlink()
    reparsed = parse_vasp_real_output_directory(
        VaspRealOutputDirectoryRequest(
            task_id="task.vasp.real.missing",
            run_label="clean_slab",
            output_directory=package.output_directory,
            expected_contcar_sha256=package.parsed_result.data["structure_hashes"][
                "contcar_sha256"
            ],
            expected_poscar_sha256=package.parsed_result.data["structure_hashes"]["poscar_sha256"],
            expected_atom_count=3,
            execution_evidence_ref="execution.missing",
        )
    )

    assert reparsed.parser_quality_gate.status.value == "blocked"
    assert "missing_vasprun_xml" in reparsed.parser_quality_gate.blockers


def test_real_output_parser_blocks_structure_hash_mismatch(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path, "clean_slab", -10.0)
    package = parse_vasp_real_output_directory(
        VaspRealOutputDirectoryRequest(
            task_id="task.vasp.real.hash-mismatch",
            run_label="clean_slab",
            output_directory=str(run_dir),
            expected_contcar_sha256="0" * 64,
            expected_poscar_sha256=sha256((run_dir / "POSCAR").read_bytes()).hexdigest(),
            expected_atom_count=3,
            execution_evidence_ref="execution.hash-mismatch",
        )
    )

    assert package.parser_quality_gate.status.value == "blocked"
    assert "contcar_hash_mismatch" in package.parser_quality_gate.blockers


@pytest.mark.parametrize("task_ref_type", ["calculation_task", "task", "domain_task_plan"])
def test_real_output_parser_returns_parser_only_canonical_execution_chain(
    tmp_path: Path, task_ref_type: str
) -> None:
    run_dir = _write_run(tmp_path, "chain", -10.0)
    task_id = "task.vasp.real.chain"
    context = CanonicalExecutionContext.issue(
        research_decision_package_ref=DomainRef(
            ref_id="rdp.vasp.real.chain", ref_type="research_decision_package"
        ),
        task_graph_ref=DomainRef(ref_id="graph.vasp.real.chain", ref_type="task_graph"),
        task_ref=DomainRef(ref_id=task_id, ref_type=task_ref_type),
        submission_request_ref=DomainRef(
            ref_id="submit.vasp.real.chain", ref_type="submission_request"
        ),
        run_ref=DomainRef(ref_id="run.vasp.real.chain", ref_type="run"),
    )
    package = parse_vasp_real_output_directory(
        VaspRealOutputDirectoryRequest(
            task_id=task_id,
            run_label="chain",
            output_directory=str(run_dir),
            expected_contcar_sha256=sha256((run_dir / "CONTCAR").read_bytes()).hexdigest(),
            expected_poscar_sha256=sha256((run_dir / "POSCAR").read_bytes()).hexdigest(),
            expected_atom_count=3,
            execution_evidence_ref="execution.vasp.real.chain",
        ),
        run_handle=RunHandle(
            run_id="run.vasp.real.chain",
            task_id=task_id,
            runner_profile_id="local.fake",
            canonical_execution_chain=context.bind_run(context.run_ref),
        ),
    )

    assert package.parser_receipt is not None
    assert package.parser_receipt.task_ref == context.task_ref
    assert package.canonical_execution_chain is not None
    assert package.canonical_execution_chain.parser_receipt_ref == package.parser_receipt.ref()
    assert package.canonical_execution_chain.qualification_result_ref is None


def test_real_output_parser_preserves_base_chain_when_parser_receipt_is_missing(
    tmp_path: Path,
) -> None:
    task_id = "task.vasp.real.no-output"
    context = CanonicalExecutionContext.issue(
        research_decision_package_ref=DomainRef(
            ref_id="rdp.vasp.real.no-output", ref_type="research_decision_package"
        ),
        task_graph_ref=DomainRef(ref_id="graph.vasp.real.no-output", ref_type="task_graph"),
        task_ref=DomainRef(ref_id=task_id, ref_type="calculation_task"),
        submission_request_ref=DomainRef(
            ref_id="submit.vasp.real.no-output", ref_type="submission_request"
        ),
        run_ref=DomainRef(ref_id="run.vasp.real.no-output", ref_type="run"),
    )
    base_chain = context.bind_run(context.run_ref)
    package = parse_vasp_real_output_directory(
        VaspRealOutputDirectoryRequest(
            task_id=task_id,
            run_label="missing",
            output_directory=str(tmp_path / "missing"),
        ),
        run_handle=RunHandle(
            run_id="run.vasp.real.no-output",
            task_id=task_id,
            runner_profile_id="local.fake",
            canonical_execution_chain=base_chain,
        ),
    )

    assert package.parser_receipt is None
    assert package.canonical_execution_chain == base_chain


def test_real_output_analysis_blocks_unconverged_run(tmp_path: Path) -> None:
    request = _analysis_request(tmp_path)
    request = request.model_copy(
        update={
            "clean_slab": _parse_run(tmp_path, "clean_slab_unconverged", -10.0, converged=False),
        }
    )

    result = analyze_vasp_real_adsorption_outputs(request)

    assert result.qualification_gate.status.value == "blocked"
    assert "clean_slab:outcar_required_accuracy_missing" in result.qualification_gate.blockers
    assert "clean_slab:ionic_convergence_not_proven" in result.qualification_gate.blockers


def test_site_masks_follow_reordered_substrate_not_just_frozen_counts(tmp_path):
    request = _analysis_request(tmp_path)
    # Two distinct Pt sites, one C reference. Match the same sites in reverse order.
    packages = {}
    for role, atoms, species in (
        ("clean_slab", (0, 1), "Pt\n2"),
        ("isolated_adsorbate", (2,), "C\n1"),
        ("slab_adsorbate", (0, 1, 2), "Pt C\n2 1"),
    ):
        path = _write_run(tmp_path, role + "-sites", -5, atoms=atoms)
        for name in ("POSCAR", "CONTCAR"):
            file = path / name
            lines = file.read_text().splitlines()
            lines[5:7] = species.splitlines()
            if role == "slab_adsorbate":
                lines[9], lines[10] = lines[10], lines[9]
            if role == "isolated_adsorbate":
                lines[9] = lines[9].replace("F F F", "T T T")
            file.write_text("\n".join(lines) + "\n")
        if role == "slab_adsorbate":
            _sync_force_positions(path)
        packages[role] = _parse_directory(path, role, atom_count=len(atoms))

    def review():
        return analyze_vasp_real_adsorption_outputs(request.model_copy(update=packages)).report

    assert review()["qualification_status"] == "pass"
    path = Path(packages["slab_adsorbate"].output_directory)
    for name in ("POSCAR", "CONTCAR"):
        file = path / name
        lines = file.read_text().splitlines()
        lines[9] = lines[9].replace("T T T", "T T F")
        lines[10] = lines[10].replace("T T F", "T T T")
        file.write_text("\n".join(lines) + "\n")
    packages["slab_adsorbate"] = _parse_directory(path, "slab_adsorbate")
    result = review()
    assert result["surface_review"]["substrate_mask_check"] == {"Pt": "different_masks_at_same_direct_sites"}
    assert result["blockers"] == ["covered_clean_constraint_mismatch"]
