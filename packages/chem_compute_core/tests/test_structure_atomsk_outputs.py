"""Atomsk file ownership and process outcome boundaries using isolated file fixtures."""

from __future__ import annotations

import os

import pytest
from _mcp_test_helpers import import_structure_server


@pytest.fixture
def run_atomsk():
    return import_structure_server().implementation_structure_run_atomsk


def _args(root):
    return dict(
        workdir=str(root),
        args=["--create", "fcc", "3.60", "Cu", "POSCAR"],
        expected_outputs=["POSCAR"],
    )


def _forbid(**_kwargs):
    pytest.fail("unsafe destination reached Atomsk")


@pytest.mark.parametrize("case", ["escape", "duplicate", "dangling", "old", "overwrite", "empty"])
def test_refuse_ambiguous_or_occupied_output_before_running(tmp_path, case, run_atomsk):
    work = tmp_path / "scratch"
    work.mkdir()
    args = _args(work)
    output = work / "POSCAR"
    old = tmp_path / "original"
    old.write_bytes(b"prior")
    error = ValueError
    if case == "escape":
        args["expected_outputs"] = ["../other"]
    elif case == "duplicate":
        args["expected_outputs"].append(str(output))
    elif case == "dangling":
        output.symlink_to(tmp_path / "absent")
        error = FileExistsError
    elif case == "old":
        output.write_bytes(b"old output")
        error = FileExistsError
    elif case == "overwrite":
        args["args"].append("-ow")
    elif case == "empty":
        args.pop("expected_outputs")
    with pytest.raises(error):
        run_atomsk(args, process_executor=_forbid)
    assert old.read_bytes() == b"prior"
    if case == "old":
        assert output.read_bytes() == b"old output"


@pytest.mark.parametrize(
    "failure",
    [
        "empty",
        "partial",
        "hardlink",
        "symlink",
        "directory",
        "nonzero",
        "reported",
        "missing_second",
    ],
)
def test_partial_files_or_error_diagnostics_cannot_promote_success(tmp_path, failure, run_atomsk):
    args = _args(tmp_path)
    output = tmp_path / "POSCAR"
    old = tmp_path / "old"
    old.write_bytes(b"prior")
    if failure == "missing_second":
        args["expected_outputs"].append("other.xyz")

    def execute(**_kwargs):
        stdout = ""
        if failure == "empty":
            output.touch()
        elif failure == "directory":
            output.mkdir()
        elif failure == "hardlink":
            os.link(old, output)
        elif failure == "symlink":
            output.symlink_to(old)
        else:
            output.write_bytes(b"partial")
            if failure == "partial":
                stdout = "terminated successfully!\n |  X!X ERRORS:   1    |"
            elif failure == "reported":
                stdout = "X!X ERROR: invalid lattice parameter"
        failed = failure == "nonzero"
        return dict(
            status="failed" if failed else "completed",
            exit_code=1 if failed else 0,
            failure_class="nonzero_exit" if failed else None,
            stdout=stdout,
            stderr="",
            can_promote_to_success=False,
        )

    result = run_atomsk(args, process_executor=execute)
    assert result["status"] == "failed" and result["can_promote_to_success"] is False
    assert result["exit_code"] == int(failure == "nonzero")
    assert output.exists() and old.read_bytes() == b"prior"
    if failure == "nonzero":
        assert result["failure_class"] == "nonzero_exit"
    elif failure in {"partial", "reported"}:
        assert result["failure_class"] == "atomsk_reported_error"
    else:
        assert result["failure_class"] == "atomsk_expected_output_missing_or_empty"
    with pytest.raises(FileExistsError):
        run_atomsk(args, process_executor=_forbid)


def test_help_does_not_require_a_structure(tmp_path, run_atomsk):
    def help_only(**kwargs):
        assert kwargs["command"][-1] == "--help" and not kwargs["expected_outputs"]
        return {
            "status": "completed",
            "stdout": "Usage\nX!X ERRORS: 0",
            "can_promote_to_success": False,
        }

    result = run_atomsk({"workdir": str(tmp_path)}, process_executor=help_only)
    assert result["status"] == "completed" and not result["can_promote_to_success"]
