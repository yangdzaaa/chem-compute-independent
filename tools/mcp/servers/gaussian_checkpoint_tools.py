"""Adapt existing checkpoint and cube utilities without claiming scientific qualification."""

from __future__ import annotations

import tempfile
from contextlib import nullcontext
from pathlib import Path, PurePosixPath

from chem_compute_gaussian.postprocess import GaussianCubeProperty, cube_keyword
from chem_mcp_shared import (
    JsonDict,
    local_command_path,
    optional_string,
    quote_linux,
    run_process,
    run_remote_process,
)

from servers.gaussian_remote_authorization import remote_validate_compute_authorization
from servers.gaussian_toolkit_runtime import (
    _block,
    _command_found,
    _developer_utility_boundary,
    toolkit,
)


def gaussian_check_chk(arguments: JsonDict) -> JsonDict:
    backend = optional_string(arguments.get("backend")) or "local"
    chk_path = str(arguments["chk_path"])
    if backend in {"remote", "ssh"}:
        if any(key in arguments for key in ("expected", "segment_index", "log_path", "fchk_path")):
            return _block("checkpoint_binding_requires_local_files")
        module = optional_string(arguments.get("module")) or "Gaussian/16.A03"
        command = "\n".join(
            [
                "set -e",
                f"module load {quote_linux(module)} >/dev/null",
                f"test -f {quote_linux(chk_path)}",
                f"chkchk {quote_linux(chk_path)} >/dev/null",
            ]
        )
        result = run_remote_process(
            target=optional_string(arguments.get("target")),
            remote_command="bash -lc " + quote_linux(command),
            timeout_seconds=int(arguments.get("timeout_seconds") or 120),
            tool_id="chkchk",
            side_effect_level="P3_remote_read",
        )
        return toolkit.boundary_payload(
            {**result, **_developer_utility_boundary("chkchk")},
            status="ok" if result.get("status") == "completed" else "BLOCK",
            side_effect_level="P3_remote_read",
        )
    workdir = Path(optional_string(arguments.get("workdir")) or ".").absolute()
    path = workdir / chk_path
    if not path.is_file() or not path.stat().st_size:
        return _block(
            "missing_input",
            {
                "path": str(path),
                "tool": "chkchk",
                **_developer_utility_boundary("chkchk"),
            },
        )
    fchk_path = workdir / str(arguments["fchk_path"]) if arguments.get("fchk_path") else None
    log_path = workdir / str(arguments["log_path"]) if arguments.get("log_path") else None
    fchk = checkpoint_sidecar_summary(fchk_path)
    strict = "expected" in arguments or "segment_index" in arguments
    binding: JsonDict = {"verified": False, "blockers": ["checkpoint_sidecars_required"]}
    if fchk_path and fchk_path.is_file() and log_path and log_path.is_file():
        from chem_compute_gaussian.checkpoint_binding import inspect_binding

        try:
            binding, final_geometry = inspect_binding(
                path, fchk_path, log_path, segment_index=arguments.get("segment_index"),
                expected=arguments.get("expected", {}),
            )
        except (OSError, ValueError, OverflowError) as exc:
            reason = str(exc)
            if strict or reason != "checkpoint_log_size_limit":
                return _block(reason if reason.startswith("checkpoint_") else "checkpoint_binding_unreadable")
            # A full identity join needs one bounded log snapshot. Preserve
            # the original streaming summary for large, unpinned sidecars.
            binding["blockers"] = [reason]
            final_geometry = parse_fchk_final_geometry(fchk_path)
    else:
        final_geometry = parse_fchk_final_geometry(fchk_path) if fchk_path and fchk_path.is_file() else {}
    if "segment" in binding:
        log = {
            **checkpoint_sidecar_summary(log_path), "normal_termination": binding["normal_termination"],
            "segment": binding["segment"], "failure_class": binding["failure_class"],
        }
    elif "segment_index" in arguments:
        log = {**checkpoint_sidecar_summary(log_path), "normal_termination": None}
    else:
        log = gaussian_log_sidecar_summary(log_path)
    blockers = [issue for issue in binding["blockers"] if strict or issue.endswith("_mismatch")
                or issue == "checkpoint_overwritten_by_later_segment"]
    return toolkit.boundary_payload(
        {
            "path": str(path),
            "size": path.stat().st_size,
            "chk": {"path": str(path), "exists": True, "size": path.stat().st_size},
            "fchk": fchk,
            "log": log,
            "binding": binding,
            "blockers": blockers,
            "consistency": {
                "normal_termination": log.get("normal_termination"),
                "fchk_available": fchk.get("exists"),
                "chk_available": True,
            },
            "final_geometry": final_geometry,
            **_developer_utility_boundary("checkpoint_summary"),
        },
        status="BLOCK" if blockers else "ok",
        side_effect_level="P0_readonly",
    )


def gaussian_formchk(arguments: JsonDict) -> JsonDict:
    return _gaussian_file_utility(
        arguments,
        utility="formchk",
        inputs=[str(arguments["chk_path"])],
        outputs=[str(arguments["fchk_path"])],
        remote_args=[str(arguments["chk_path"]), str(arguments["fchk_path"])],
        local_args=[str(arguments["chk_path"]), str(arguments["fchk_path"])],
    )


def gaussian_unfchk(arguments: JsonDict) -> JsonDict:
    return _gaussian_file_utility(
        arguments,
        utility="unfchk",
        inputs=[str(arguments["fchk_path"])],
        outputs=[str(arguments["chk_path"])],
        remote_args=[str(arguments["fchk_path"]), str(arguments["chk_path"])],
        local_args=[str(arguments["fchk_path"]), str(arguments["chk_path"])],
    )


def gaussian_extract_geometry_from_chk(arguments: JsonDict) -> JsonDict:
    return _gaussian_file_utility(
        arguments,
        utility="newzmat",
        inputs=[str(arguments["chk_path"])],
        outputs=[],
        remote_args=["-ichk", str(arguments["chk_path"]), "-oxyz", "-"],
        local_args=["-ichk", str(arguments["chk_path"]), "-oxyz", "-"],
    )


def checkpoint_sidecar_summary(path: Path | None) -> JsonDict:
    if path is None:
        return {"exists": False, "path": None}
    return {
        "exists": path.is_file(),
        "path": str(path),
        "size": path.stat().st_size if path.exists() and path.is_file() else None,
    }


def gaussian_log_sidecar_summary(path: Path | None) -> JsonDict:
    if path is None:
        return {"exists": False, "path": None, "normal_termination": None}
    if not path.is_file():
        return {"exists": False, "path": str(path), "normal_termination": None}
    summary = toolkit.diagnose_failure({"path": str(path)})
    return {
        "exists": True,
        "path": str(path),
        "size": path.stat().st_size,
        "normal_termination": summary["gaussian_normal_termination"],
        "failure_class": summary["failure_class"],
    }


def parse_fchk_final_geometry(path: Path) -> JsonDict:
    from chem_compute_gaussian.checkpoint import checkpoint_geometry

    return checkpoint_geometry(path)


def cube_handler(kind: str):
    def _handler(arguments: JsonDict) -> JsonDict:
        if kind == "mo" and (type(arguments.get("mo")) is not int or arguments["mo"] < 1):
            return _block("gaussian_mo_requires_positive_one_based_index", {"tool": "cubegen"})
        prop = {
            "density": {"frozen_core": "density", "full": "full_density"}.get(
                arguments.get("density_scope", "frozen_core")
            ),
            "spin": "spin_density",
            "esp": "electrostatic_potential",
            "mo": {"default": "molecular_orbital", "alpha": "alpha_orbital", "beta": "beta_orbital"}.get(
                arguments.get("spin", "default")
            ),
        }[kind]
        if not prop:
            return _block("invalid_cube_selector", {"tool": "cubegen"})
        cube_arg = cube_keyword(GaussianCubeProperty(prop), arguments.get("mo"))
        result = _gaussian_file_utility(
            arguments,
            utility="cubegen",
            inputs=[str(arguments["fchk_path"])],
            outputs=[str(arguments["cube_path"])],
            remote_args=[
                "1",
                cube_arg,
                str(arguments["fchk_path"]),
                str(arguments["cube_path"]),
                optional_string(arguments.get("grid")) or "0",
                "h",
            ],
            local_args=[
                "1",
                cube_arg,
                str(arguments["fchk_path"]),
                str(arguments["cube_path"]),
                optional_string(arguments.get("grid")) or "0",
                "h",
            ],
        )

        result["cube_property"] = prop
        result["cube_keyword"] = cube_arg
        return result

    return _handler


def gaussian_restart_from_chk(arguments: JsonDict) -> JsonDict:
    return _checkpoint_render(arguments, "restart")


def _checkpoint_render(arguments: JsonDict, job_keyword: str) -> JsonDict:
    kind = {"freq": "checkpoint_freq", "pop=full": "checkpoint_population", "restart": "checkpoint_restart"}[job_keyword]
    try:
        proof = arguments.get("checkpoint_evidence")
        if proof is None:
            return toolkit.write_gaussian_input(kind, arguments)
        from chem_compute_gaussian.checkpoint_binding import check_continuation

        old = arguments["old_checkpoint"]
        if not toolkit.checkpoint_basename(old) or not toolkit.checkpoint_basename(arguments["checkpoint"]):
            return _block("distinct_task_local_old_checkpoint_and_checkpoint_required")
        # The router writes to a private staging directory. Gaussian resolves
        # Link 0 basenames in its run directory, not in that temporary folder.
        supplied = Path(proof["chk_path"]).absolute()
        if old != supplied.name:
            return _block("checkpoint_input_path_mismatch")
        workdir = supplied.parent.resolve()
        destination = workdir / arguments["checkpoint"]
        if (destination.exists() or destination.is_symlink()
                or destination.name.casefold() == Path(arguments["output_path"]).name.casefold()):
            return _block("checkpoint_destination_not_fresh")
        check = gaussian_check_chk(proof)
        binding = check.get("binding") or {}
        if not binding.get("verified") and not (job_keyword == "restart" and binding.get("restart_identity_verified")):
            return _block("verified_parent_checkpoint_required", {"binding": binding, "issues": check["blockers"]})
        if job_keyword == "restart" and binding.get("restart_identity_verified") and not arguments.get("route"):
            arguments = {**arguments, "route": toolkit.optimization_restart_route(binding["route"])}
        rendered = toolkit.render_checkpoint_input(kind, arguments)
        check_continuation(binding, old, rendered.route, arguments)
        return {**toolkit.write_gaussian_input(kind, arguments), "parent_binding": binding,
                "checkpoint_workdir": str(workdir), "recheck_before_execution": True}
    except ValueError as exc:
        return _block(str(exc), {"kind": kind})


def _gaussian_file_utility(
    arguments: JsonDict,
    *,
    utility: str,
    inputs: list[str],
    outputs: list[str],
    remote_args: list[str],
    local_args: list[str],
) -> JsonDict:
    backend = optional_string(arguments.get("backend")) or "local"
    cwd = Path(optional_string(arguments.get("workdir")) or tempfile.gettempdir())
    missing = [] if backend in {"remote", "ssh"} else [
        name for name in inputs if not (cwd / name).is_file() or not (cwd / name).stat().st_size
    ]
    if missing:
        return _block(
            "missing_input",
            {
                "missing_inputs": missing,
                "tool": utility,
                **_developer_utility_boundary(utility),
            },
        )
    if backend in {"remote", "ssh"}:
        side_effect_level = "P4_remote_file_write" if outputs else "P3_remote_read"
        workdir = optional_string(arguments.get("workdir"))
        paths = [PurePosixPath(workdir or "", path) for path in inputs + outputs]
        if any(not path.is_absolute() or ".." in path.parts or not path.name for path in paths):
            return _block("absolute_utility_paths_or_workdir_required", {"tool": utility})
        if outputs:
            authorization = remote_validate_compute_authorization(
                {
                    "target": arguments.get("target"),
                    "authorization_ticket": arguments.get("authorization_ticket"),
                    "authorization_ticket_path": arguments.get("authorization_ticket_path"),
                    "intended_actions": [utility],
                    "remote_paths": [str(path) for path in paths],
                }
            )
            if not authorization.get("authorized"):
                return toolkit.boundary_payload(
                    {
                        "status": "BLOCK",
                        "tool": utility,
                        "authorization": authorization,
                        "blockers": authorization.get("blockers")
                        or ["authorization_ticket_required"],
                        **_developer_utility_boundary(utility),
                    },
                    status="BLOCK",
                    scientific_gate_status="not_evaluated",
                    side_effect_level=side_effect_level,
                )
        module = optional_string(arguments.get("module")) or "Gaussian/16.A03"
        cd = f"cd {quote_linux(workdir)}" if workdir else ":"
        lines = [
            "set -e",
            "umask 077",
            f"module load {quote_linux(module)} >/dev/null",
            cd,
            "command -v " + quote_linux(utility) + " >/dev/null",
            *(
                f'test "$(cd -P -- {quote_linux(str(parent))} && pwd -P)" = {quote_linux(str(parent))}'
                for parent in dict.fromkeys(path.parent for path in paths)
            ),
            f"test -f {quote_linux(str(paths[0]))}",
            f"test ! -L {quote_linux(str(paths[0]))}",
            f"test -s {quote_linux(str(paths[0]))}",
        ]
        args = [quote_linux(arg) for arg in remote_args]
        if outputs:
            # Generate privately, then publish with a no-replace hard link.
            # Checking only before launch would still race a concurrent writer.
            output = paths[-1]
            lines.extend([
                f"dest={quote_linux(str(output))}",
                'if test -e "$dest" || test -L "$dest"; then echo output_path_exists >&2; exit 73; fi',
                f"stage=$(mktemp -d -- {quote_linux(str(output.parent / '.g16-XXXXXXXX'))})",
                'export GAUSS_SCRDIR="$stage"',
                f'file="$stage"/{quote_linux(output.name)}',
                """trap 'rm -f -- "$file"; rmdir -- "$stage"' EXIT""",
            ])
            args[3 if utility == "cubegen" else 1] = '"$file"'
        lines.append(f"{quote_linux(utility)} " + " ".join(args))
        if outputs:
            lines.extend([
                'test -s "$file" && test -f "$file" && test ! -L "$file" || exit 74',
                'ln -T -- "$file" "$dest"',
            ])
        command = "\n".join(lines)
        result = run_remote_process(
            target=optional_string(arguments.get("target")),
            remote_command="bash -lc " + quote_linux(command),
            timeout_seconds=int(arguments.get("timeout_seconds") or 300),
            tool_id=utility,
            side_effect_level=side_effect_level,
        )
        if result.get("exit_code") in {73, 74}:
            result["blockers"] = ["output_path_exists" if result["exit_code"] == 73 else "utility_output_missing"]
        return toolkit.boundary_payload(
            {**result, **_developer_utility_boundary(utility)},
            status="ok" if result.get("status") == "completed" else "BLOCK",
            scheduler_completed=None,
            side_effect_level=side_effect_level,
        )
    dest = cwd / outputs[0] if outputs else None
    if dest and (dest.exists() or dest.is_symlink()):
        return _block("output_path_exists", {"tool": utility, **_developer_utility_boundary(utility)})
    if dest and not dest.parent.is_dir():
        return _block("output_directory_missing", {"tool": utility, **_developer_utility_boundary(utility)})
    executable = local_command_path(utility)
    if executable == utility and not _command_found(utility):
        return _block(
            "missing_command",
            {"tool": utility, **_developer_utility_boundary(utility)},
        )
    stage = tempfile.TemporaryDirectory(dir=dest.parent, prefix=".g16-") if dest else nullcontext()
    with stage as directory:
        if dest:
            generated = Path(directory) / dest.name
            local_args[3 if utility == "cubegen" else 1] = str(generated)
        result = run_process(
            command=[executable, *local_args],
            workdir=str(cwd),
            timeout_seconds=int(arguments.get("timeout_seconds") or 300),
            expected_outputs=[],
            tool_id=utility,
            env_id="local",
            side_effect_level="P2_local_file_write" if outputs else "P0_readonly",
            qualification_boundary="Gaussian utility execution only",
        )
        if dest and result.get("status") == "completed":
            if generated.is_symlink() or not generated.is_file() or not generated.stat().st_size:
                result.update(status="BLOCK", blockers=["utility_output_missing"])
            else:
                try:
                    dest.hardlink_to(generated)
                except FileExistsError:
                    result.update(status="BLOCK", blockers=["output_path_exists"])
                except OSError:
                    result.update(status="BLOCK", blockers=["utility_output_publish_failed"])
                else:
                    result["artifacts"] = [{"path": str(dest), "exists": True, "size": generated.stat().st_size}]
    return toolkit.boundary_payload(
        {**result, **_developer_utility_boundary(utility)},
        status="ok" if result.get("status") == "completed" else "BLOCK",
        side_effect_level="P2_local_file_write" if outputs else "P0_readonly",
    )
