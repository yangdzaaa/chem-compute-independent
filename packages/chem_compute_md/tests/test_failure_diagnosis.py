from chem_compute_md.failure_diagnosis import diagnose_gromacs_failure


def test_native_grompp_warning_limit_is_a_recoverable_preprocessing_symptom():
    result = diagnose_gromacs_failure(
        raw_state="FAILED",
        logs={
            "run.slurm.err": (
                "WARNING 1 [file r3541_nvt.mdp]:\n"
                "  You are not using center of mass motion removal\n"
                "Fatal error:\nToo many warnings (1).\n"
            ),
        },
    )
    assert {row["code"] for row in result} == {
        "gromacs_fatal_error", "gromacs_grompp_warnings_rejected",
    }
    assert {row["source"] for row in result} == {"run.slurm.err"}


def test_segmentation_fault_is_symptom_not_root_cause():
    result = diagnose_gromacs_failure(
        raw_state="FAILED", logs={"md.slurm.err": "Segmentation fault (core dumped) token=secret"}
    )
    assert [item["code"] for item in result] == ["gromacs_segmentation_fault"]
    assert "secret" not in str(result)
    assert result[0]["certainty"] == "symptom"


def test_constraints_and_fatal_errors_are_observations():
    result = diagnose_gromacs_failure(
        raw_state="FAILED", logs={"md.log": "LINCS WARNING\nFatal error:\n"}
    )
    assert {item["code"] for item in result} == {
        "gromacs_constraint_warning",
        "gromacs_fatal_error",
    }


def test_scheduler_oom_does_not_require_log_marker():
    result = diagnose_gromacs_failure(raw_state="OUT_OF_MEMORY", logs={})
    assert result[0]["code"] == "scheduler_out_of_memory"
    assert result[0]["certainty"] == "scheduler_observation"
