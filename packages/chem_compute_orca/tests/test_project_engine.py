from __future__ import annotations

from pathlib import Path

import pytest
from chem_compute_orca.project_engine import OrcaProjectEngine

INPUT = b"! HF STO-3G Opt Freq\n%pal nprocs 2 end\n%maxcore 256\n* xyz 0 1\nH 0 0 0\nH 0 0 0.8\n*\n"
RESOURCES = {"nodes": 1, "ntasks": 2, "mem": "1GB", "partition": "test", "walltime": "00:05:00"}


@pytest.mark.parametrize("exclusive", [True, False])
def test_orca_preserves_scheduler_options(exclusive):
    script = OrcaProjectEngine(None).script({
        "input_file": "oh.inp", "job_name": "oh_freq",
        "resources": {**RESOURCES, "exclusive": exclusive, "walltime": "1-01:00:00"},
    })
    assert script.count("#SBATCH --exclusive\n") == int(exclusive)
    assert "#SBATCH --time=1-01:00:00\n" in script
    assert "#SBATCH --job-name=oh_freq\n" in script
    assert "#SBATCH --ntasks=2\n" in script
    assert "oh.out" in script


def test_geometry_dependency_cannot_double_as_an_orbital_restart():
    inp = b'! HF STO-3G MOREAD Opt\n%moinp "START.coords"\n%maxcore 256\n* xyzfile 0 1 "start.coords"\n'
    xyz = b"2\nhydrogen\nH 0 0 0\nH 0 0 .8\n"
    args = {"resources": {**RESOURCES, "ntasks": 1}}
    result = OrcaProjectEngine(None).check(
        {"h2.inp": inp, "start.coords": xyz, "START.coords": b"gbw"}, args
    )
    assert "orca_geometry_dependency_has_conflicting_role" in result["blockers"]


def test_geometry_dependency_cannot_be_collected_as_an_output():
    inp = b'! HF STO-3G Opt\n%maxcore 256\n* xyzfile 0 1 "Start.XYZ"\n'
    xyz = b"2\nhydrogen\nH 0 0 0\nH 0 0 0.8\n"
    args = {"resources": {**RESOURCES, "ntasks": 1}}
    engine = OrcaProjectEngine(None)
    assert engine.check({"new.inp": inp, "Start.XYZ": xyz}, args)["can_submit"]
    result = engine.check({"start.inp": inp, "Start.XYZ": xyz}, args)
    assert "orca_restart_dependency_conflicts_with_output:start.xyz" in result["blockers"]
    assert not result["can_submit"]


def test_embedding_and_hessian_are_required_input_dependencies():
    inp = b'%pointcharges "env.pc"\n%geom InHess Read InHessName "old.hess" end\n' + INPUT.replace(
        b" Opt", b" CPCM(water) OptTS"
    )
    checked = OrcaProjectEngine(None).check({"h2.inp": inp}, {"resources": RESOURCES})
    assert not checked["can_submit"]
    assert checked["input_audit"]["solvent_requests"] == [{"model": "CPCM", "solvent": "water"}]
    for name in ("env.pc", "old.hess"):
        assert "orca_input_dependency_missing:" + name in checked["blockers"]


def test_native_orca_resources_and_launch_contract():
    engine = OrcaProjectEngine(None)
    arguments = {
        "resources": RESOURCES,
        "input_file": "h2.inp",
        "module": "ORCA/6.1",
        "executable": "/software/orca/orca",
    }
    checked = engine.check({"h2.inp": INPUT}, arguments)
    assert checked["can_submit"], checked
    script = engine.script(arguments)
    assert "#SBATCH --ntasks=2" in script
    assert "#SBATCH --cpus-per-task=1" in script
    assert "OMP_NUM_THREADS=1" in script
    assert "mpirun" not in script
    assert '"$orca_executable"' in script
    assert "h2.out" in script
    assert all(
        name in engine.output_names(arguments)
        for name in [
            "h2.hess",
            "h2.gbw",
            "h2.xyz",
            "h2.trj",
            "h2_trj.xyz",
            "h2.property.txt",
            "h2.opt",
            "h2.densities",
            "h2.densitiesinfo",
            "h2.carthess",
            "h2.bibtex",
        ]
    )


@pytest.mark.parametrize(
    "resources, expected",
    [
        ({**RESOURCES, "ntasks": 4}, "orca_nprocs_resource_mismatch"),
        ({**RESOURCES, "mem": "128M"}, "orca_maxcore_exceeds_allocated_memory"),
    ],
)
def test_native_orca_input_and_scheduler_resources_must_agree(resources, expected):
    result = OrcaProjectEngine(None).check({"h2.inp": INPUT}, {"resources": resources})
    assert not result["can_submit"]
    assert expected in result["blockers"]


def test_native_external_geometry_stays_in_the_same_immutable_bundle(tmp_path):
    geometry = tmp_path / "h2.xyz"
    geometry.write_text("2\nH2\nH 0 0 0\nH 0 0 .8\n")
    source = tmp_path / "h2.inp"
    source.write_text('! HF STO-3G\n%pal nprocs 2 end\n%maxcore 256\n* xyzfile 0 1 "h2.xyz"\n')
    engine = OrcaProjectEngine(None)
    files = engine.sources({"project_root": str(tmp_path), "input_path": "h2.inp"})
    assert files == {"h2.inp": source, "h2.xyz": geometry}
    contents = {name: Path(path).read_bytes() for name, path in files.items()}
    result = engine.check(contents, {"resources": RESOURCES})
    assert result["can_submit"], result
    assert result["input_audit"]["atom_count"] == 2
    plan = {"input_file": source.name, "_project_preparation_plan": {"check": result}}
    assert "h2.xyz" not in engine.output_names(plan)
    assert "h2.out" in engine.output_names(plan)
    contents.pop("h2.xyz")
    assert (
        "orca_input_dependency_missing:h2.xyz"
        in engine.check(contents, {"resources": RESOURCES})["blockers"]
    )


@pytest.mark.parametrize("suffix", [".carthess", ".opt", ".property.txt", ".densities", ".bibtex"])
def test_immutable_input_cannot_share_an_orca_generated_name(suffix):
    result = OrcaProjectEngine(None).check(
        {"h2.inp": INPUT, "h2" + suffix: b"existing"}, {"resources": RESOURCES}
    )
    assert "orca_restart_dependency_conflicts_with_output:h2" + suffix in result["blockers"]


def test_malformed_resources_return_structured_configuration_errors():
    result = OrcaProjectEngine(None).check({"h2.inp": INPUT}, {"resources": ["not a mapping"]})
    assert not result["can_submit"] and "resources_object_required" in result["configuration_blockers"]


@pytest.mark.parametrize(("mem", "key", "reason"), [
    ("640MB", "warnings", "orca_maxcore_above_75_percent_of_allocation"),
    ("256MB", "blockers", "orca_maxcore_exceeds_allocated_memory"),
])
def test_memory_review_does_not_require_queue_information(mem, key, reason):
    raw = b"! HF STO-3G SP\n%maxcore 512\n* xyz 0 1\nH 0 0 0\nH 0 0 0.74\n*\n"
    result = OrcaProjectEngine(None).check(
        {"h2.inp": raw}, {"resources": {"nodes": 1, "ntasks": 1, "mem": mem}},
    )
    assert "explicit_walltime_required" in result["configuration_blockers"]
    assert reason in result[key] and not result["can_submit"]


@pytest.mark.parametrize("memory", ["512K", "1048577KB"])
def test_kilobyte_allocations_are_not_truncated_to_integer_megabytes(memory):
    script = OrcaProjectEngine(None).script({"input_file": "o.inp", "resources": {**RESOURCES, "mem": memory}})
    assert "#SBATCH --mem=" + memory.removesuffix("B") + "\n" in script


@pytest.mark.parametrize("unit", ["", " Bohrs"])
def test_external_final_geometry_recovery_updates_xyz_and_preserves_input(monkeypatch, tmp_path, unit):
    import chem_compute_orca.project_engine as module
    from ase.units import Bohr

    factor = Bohr if unit else 1
    monkeypatch.setattr(
        module,
        "parse_output",
        lambda path: {
            "source_unchanged": True,
            "cclib": {
                "status": "ok",
                "metadata": {"keywords": ("HF STO-3G" + unit).split()},
                "data": {
                    "atomnos": [1, 1],
                    "atomcoords": [
                        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.8 * factor]],
                        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.75]],
                    ],
                    "charge": 0,
                    "mult": 1,
                },
            },
        },
    )
    original = {
        "h2.inp": f'! HF STO-3G{unit}\n* xyzfile 0 1 "h2.xyz"\n'.encode(),
        "h2.xyz": b"2\nH2\nH 0 0 0\nH 0 0 .8\n",
    }
    recovered = OrcaProjectEngine(None).final_geometry_inputs(
        original, tmp_path / "h2.out", {"input_file": "h2.inp"}
    )
    assert recovered["h2.inp"] == original["h2.inp"]
    geometry = module.OrcaWorkbenchAdapter().read_structure("h2.xyz", recovered["h2.xyz"])
    assert geometry["positions"][1][2] == pytest.approx(0.75 / factor)


def test_final_geometry_recovery_rejects_ambiguous_compound_parent(monkeypatch, tmp_path):
    import chem_compute_orca.project_engine as module

    monkeypatch.setattr(module, "parse_output", lambda path: {
        "current_segment": {"segment_count": 2}, "source_unchanged": True,
        "cclib": {"status": "ok", "data": {"atomcoords": [[[0, 0, 0], [0, 0, 0.75]]]}}
    })
    with pytest.raises(ValueError, match="orca_final_geometry_requires_single_job_output"):
        OrcaProjectEngine(None).final_geometry_inputs(
            {"h2.inp": INPUT}, tmp_path / "h2.out", {"input_file": "h2.inp"},
        )


def test_restart_rejects_wrong_state_and_missing_or_empty_dependencies(monkeypatch, tmp_path):
    import chem_compute_orca.project_engine as module

    engine = OrcaProjectEngine(None)
    data = {"charge": 1, "mult": 2, "atomnos": [1, 1], "atomcoords": [[[0, 0, 0], [0, 0, 0.8]]]}
    monkeypatch.setattr(
        module,
        "parse_output",
        lambda path: {"source_unchanged": True, "cclib": {"status": "ok", "data": data}},
    )
    with pytest.raises(ValueError, match="charge_input_mismatch"):
        engine.final_geometry_inputs(
            {"h2.inp": INPUT}, tmp_path / "h2.out", {"input_file": "h2.inp"}
        )
    bundle = {"h2.inp": b'! MOREAD\n%moinp "prior.gbw"\n' + INPUT, "prior.gbw": b""}
    assert not engine.check(bundle, {"resources": RESOURCES})["can_submit"]
    assert not engine.check({"h2.inp": b"! MOREAD\n" + INPUT}, {"resources": RESOURCES})[
        "can_submit"
    ]


def test_geometry_recovery_requires_verified_initial_binding_and_complete_final_frame(
    monkeypatch, tmp_path
):
    import chem_compute_orca.project_engine as module

    data = {"charge": 0, "mult": 1, "atomnos": [1, 1], "atomcoords": [[[0, 0, 0], [0, 0, 0.8]]]}
    reader = {"status": "ok", "data": data, "metadata": {}}
    monkeypatch.setattr(
        module, "parse_output", lambda path: {"source_unchanged": True, "cclib": reader}
    )
    engine = OrcaProjectEngine(None)
    args = {"input_file": "h2.inp"}
    with pytest.raises(ValueError, match="input_binding_unverified"):
        engine.final_geometry_inputs({"h2.inp": INPUT}, tmp_path / "h2.out", args)
    reader["metadata"]["keywords"] = ["HF", "STO-3G", "Opt", "Freq"]
    data["atomcoords"].append([[0, 0, 0], [0, 0, float("nan")]])
    with pytest.raises(ValueError, match="complete_final_geometry_unavailable"):
        engine.final_geometry_inputs({"h2.inp": INPUT}, tmp_path / "h2.out", args)
    data["atomcoords"].pop()
    monkeypatch.setattr(module, "parse_output", lambda path: {
        "source_unchanged": True, "cclib": reader, "results_after_termination": True,
    })
    with pytest.raises(ValueError, match="ambiguous_restart_after_termination"):
        engine.final_geometry_inputs({"h2.inp": INPUT}, tmp_path / "h2.out", args)


def test_progress_observes_the_current_output_tail_without_inventing_percentage():
    engine = OrcaProjectEngine(None)
    progress = engine.progress(
        [
            {
                "name": "h2.out",
                "status": "observed",
                "truncated": True,
                "text": "GEOMETRY OPTIMIZATION CYCLE 2\n",
            }
        ],
        {"input_file": "h2.inp"},
    )
    assert progress["phase"] == "optimization"
    assert progress["percentage"] is None
    assert progress["source_file"]["truncated"]


def test_restart_explicit_orbital_and_hessian_sources_cannot_use_output_names():
    engine = OrcaProjectEngine(None)
    restart = (
        b'%scf Guess MORead MOInp "prior.gbw" end\n%geom InHess Read InHessName "prior.hess" end\n'
        + INPUT
    )
    dependency_files = {"prior.gbw": b"test-gbw", "prior.hess": b"test-hessian"}
    args = {"resources": RESOURCES}
    audit = engine.check({"new.inp": restart, **dependency_files}, args)
    assert audit["can_submit"], audit
    assert audit["input_audit"]["orbital_source"] == "prior.gbw"
    assert audit["input_audit"]["hessian_sources"] == ["prior.hess"]
    audit = engine.check({"prior.inp": restart, **dependency_files}, args)
    assert "orca_restart_dependency_conflicts_with_output:prior.gbw" in audit["blockers"]
    assert "orca_restart_dependency_conflicts_with_output:prior.hess" in audit["blockers"]
    audit = engine.check(
        {"new.inp": restart.replace(b' InHessName "prior.hess"', b""), **dependency_files}, args
    )
    assert "orca_inhess_read_requires_explicit_hessian" in audit["blockers"]
    audit = engine.check(
        {"new.inp": restart.replace(b"Guess MORead ", b""), **dependency_files}, args
    )
    assert "orca_moinp_requires_moread" in audit["blockers"]
