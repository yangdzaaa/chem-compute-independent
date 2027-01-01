"""Check on-disk GROMACS stage receipts using local stand-ins for the engine."""

import hashlib
import shlex
import subprocess

import pytest
from chem_compute_md.gromacs_commands import _gromacs_analysis_command
from packages.chem_compute_core.tests._mcp_test_helpers import (
    call_mcp_tool,
    initialize_mcp,
    instrumented_router,
    router_stdio_parameters,
    skill_example,
)
from packages.chem_compute_md.tests.test_stage_chain import plan


def _run(workdir, script, time="2", *, expect=0):
    stub = r"""
    gmx() {
        local method=$1
        shift
        if [[ "$method" == energy ]]; then
            local term end
            read -r term && read -r end || return 64
            [[ "$term" == Density && "$end" == 0 ]] || return 64
        fi
        while (( $# )); do
            case "$1" in
              -o) if [[ "$method" == energy ]]; then
                    printf '0 1000\n1 1000\n%s 1000\n3 1000\n' "$test_time" > "$2"
                  else printf '%s\n' "$2" > "$2"; fi ;;
              -pp) echo top > "$2" ;;
              -deffnm)
                for ext in cpt edr gro xtc; do echo "$2.$ext" > "$2.$ext"; done
                printf 'Finished mdrun\nMaximum force = 1\nStep Time\n100 0.2\n' > "$2.log" ;;
            esac
            shift
        done
    }
    """
    result = subprocess.run(
        ["bash", "-c", stub + "\ntest_time=$1\n" + script, "stage", time],
        cwd=workdir,
        text=True,
        capture_output=True,
    )
    assert result.returncode == expect, (result.stdout, result.stderr)
    return result


@pytest.fixture
def stages(tmp_path):
    for name in ("input.gro", "system.top"):
        (tmp_path / name).write_text(name)
    for row in plan()["pipeline"]["replicas"]:
        _run(tmp_path, row["bash"])
    return tmp_path


@pytest.mark.parametrize("stage", ["complete", "production", "npt"])
@pytest.mark.parametrize("receipt", ["sha256", "restart.sha256"])
def test_foreign_seed_manifest_cannot_validate_local_stage(stages, receipt, stage):
    script = plan(resume={"7": stage})["pipeline"]["replicas"][0]["bash"]
    # The unrelated manifest checks out perfectly, but verifies a different seed.
    record = stages / f"r7_npt.{receipt}"
    original = record.read_bytes()
    record.write_bytes((stages / f"r11_npt.{receipt}").read_bytes())
    marker = stages / "r7_stages.log"
    before = marker.read_bytes()
    exit_code = 67 if stage == "npt" and receipt == "restart.sha256" else 1
    assert "MISMATCH" in _run(stages, script, expect=exit_code).stderr
    assert marker.read_bytes() == before
    record.write_bytes(original)
    if stage == "complete":
        _run(stages, script)


@pytest.mark.parametrize("time", ["1", "0.99", "NaN", "bad"])
def test_equilibration_recheck_cannot_count_duplicate_or_invalid_times(stages, time):
    script = plan(resume={"7": "complete"}, equilibration={"npt": {"Density": [990, 1010, 5, 4]}})[
        "pipeline"
    ]["replicas"][0]["bash"]
    result = _run(stages, script, time, expect=70)
    assert "npt_Density_INVALID_SAMPLES" in result.stderr
    assert "mean" not in result.stdout and "half drift" not in result.stdout
    assert "| gmx energy" not in script
    _run(stages, script)
    assert not list(stages.glob(".md-check.*"))


def test_short_equilibration_tail_has_no_fabricated_mean(stages):
    def check(low, count):
        options = {"npt": {"Density": [low, 1100, 5, count]}}
        script = plan(resume={"7": "after_npt"}, equilibration=options)["pipeline"]["replicas"][0][
            "bash"
        ]
        return _run(stages, script, expect=70)

    short = check(900, 8)
    assert "npt_Density_INSUFFICIENT_SAMPLES 4 of 8" in short.stderr
    assert "mean" not in short.stdout and "half drift" not in short.stdout
    assert "UNSTABLE" not in short.stderr
    measured = check(1001, 4)
    assert "npt_Density_UNSTABLE" in measured.stderr
    assert "mean 1000 half drift 0" in measured.stderr
    assert not list(stages.glob(".md-check.*"))


def test_analysis_publish_requires_the_actual_nonempty_curve(tmp_path):
    root = tmp_path.resolve()
    source = root / "prod.edr"
    source.write_bytes(b"fixture")
    plan = dict(
        remote_root=str(root),
        remote_workdir=str(root),
        executable="gmx",
        module="fixture",
        analysis_source_path=str(source),
        analysis_selection="Potential",
        analysis_kind="energy",
        analysis_output_name="out.xvg",
    )
    command = shlex.split(_gromacs_analysis_command(plan))[2]
    # Keep the real shell checks, hashing and publication. No engine or remote process.
    stub = r"""
    module() { :; }
    readlink() { printf '%s\n' "${@: -1}"; }
    stat() { printf '7\n'; }
    gmx() {
        read -r term
        test "$term" = Potential
        case "$scenario" in
            empty) : > "$analysis_output";;
            foreign) echo '0 -21' > out.xvg; echo '0 -10' > "$analysis_output";;
            redirected) echo '0 -10' > "$analysis_output"; ln -s prod.edr out.xvg;;
            *) echo '0 -10' > "$analysis_output";;
        esac
    }
    """

    def run(scenario, code):
        result = subprocess.run(
            ["bash", "-c", stub + "\nscenario=$1\n" + command, "test", scenario],
            cwd=root,
            capture_output=True,
            text=True,
        )
        assert result.returncode == code, (result.stdout, result.stderr)
        return result

    target = root / "out.xvg"
    assert "EMPTY_OR_INVALID" in run("empty", 65).stderr
    assert not target.exists()
    assert "CONTENT_CONFLICT" in run("foreign", 65).stderr
    assert target.read_text() == "0 -21\n"
    target.unlink()
    # A new link appearing during analysis cannot be accepted even for equal bytes.
    source.write_text("0 -10\n")
    assert "CONTENT_CONFLICT" in run("redirected", 65).stderr
    assert target.is_symlink() and source.read_text() == "0 -10\n"
    target.unlink()
    for _ in range(2):
        result = run("valid", 0)
        assert target.read_text() == "0 -10\n"
        assert hashlib.sha256(target.read_bytes()).hexdigest() + "  out.xvg" in result.stdout


def test_analysis_cannot_bind_empty_or_ambiguous_output(tmp_path):
    # Only replace the transport function. No network or actual GROMACS.
    setup = """
import hashlib
from chem_compute_md import gromacs_runtime
empty = hashlib.sha256(b"").hexdigest()
outputs = iter([[empty], ["a"*64, "c"*64], ["a"*64]])
def analyze(**request):
    assert request["tool_id"] == "md-gromacs-analyze"
    lines = ["CHEM_MD_INPUT " + phase + " source " + "b"*64 + " 12"
             for phase in ("before", "after")]
    lines.extend(digest + "  out.xvg" for digest in next(outputs))
    return {"status": "completed", "stdout": "\\n".join(lines), "exit_code": 0}
gromacs_runtime.run_remote_process = analyze
"""

    params = router_stdio_parameters(tmp_path, CHEM_REMOTE_SSH_TARGET="md-fixture")
    with instrumented_router(params, setup) as router:
        try:
            initialize_mcp(router)
            call_mcp_tool(router, "chem_compute_list_servers", {})
            name = "md_engine_gromacs_run"
            preflight = "md_system_preflight"
            schema = call_mcp_tool(
                router,
                "chem_compute_list_tools",
                dict(server="md-engine", tools=[name, preflight], detail="full"),
            )
            assert {tool["name"] for tool in schema["tools"]} == {name, preflight}

            def call(tool, options):
                response = call_mcp_tool(
                    router,
                    "chem_compute_call_tool",
                    dict(server="md-engine", tool=tool, arguments=options),
                )
                assert "result" in response, response.get("error")
                return response["result"]

            args = skill_example(
                "chem-md-real-compute-runbook", preflight, case="gromacs_contiguous_trr"
            )
            options = args["parameters"]["gromacs_pipeline"]
            options.update(
                resume={"17": "complete"},
                equilibration={"npt": {"Temperature": [295, 305, 5, 4]}},
            )
            preview = call(preflight, args)
            script = preview["pipeline"]["replicas"][0]["bash"]
            assert "<<< $'Temperature\\n0'" in script
            subprocess.run(["bash", "-n"], input=script, text=True, check=True, cwd=tmp_path)
            request = dict(
                remote_root=str(tmp_path),
                remote_workdir=str(tmp_path / "inputs"),
                operation="analyze",
                analysis_source_path="prod.edr",
                analysis_selection="Potential",
                analysis_kind="energy",
                analysis_output_name="out.xvg",
                execute=True,
            )
            for _ in range(2):
                rejected = call(name, request)
                assert not rejected["analysis_performed"], rejected.get("blockers")
                assert not rejected["analysis_result"]["analysis_input_identity"]
            accepted = call(name, request)
            assert accepted["analysis_performed"]
            assert accepted["artifact_manifest"]["present"][0]["remote_sha256"] == "a" * 64
            assert "r17_npt_RESTART_MISMATCH" in script
        finally:
            router.stdin.close()
