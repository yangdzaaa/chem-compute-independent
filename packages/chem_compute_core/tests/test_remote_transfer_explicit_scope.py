"""Exercise explicit target roots, without site-wide root configuration or network I/O."""

import hashlib
import os

import pytest
from _mcp_router_helpers import load_mcp_module
from test_remote_collect_failed_download import collector_case as collector_case
from test_remote_offline_routes import CLUSTER, TRANSFER, _admitted
from test_remote_offline_routes import router as router


@pytest.mark.parametrize("roots", [
    '{"fixture.invalid":"/a","fixture.invalid":"/b"}',
    '{"fixture.invalid":"/a","fixture\\u002einvalid":"/a"}',
    '{"fixture.invalid":"//ambiguous/scope"}',
    '{"fixture.invalid":"/./"}',
])
def test_ambiguous_remote_roots_fail_before_client(monkeypatch, roots):
    from chem_compute_core.runtime_support import remote_project_root_for_target

    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", roots)
    assert remote_project_root_for_target("fixture.invalid") == (None, "remote_project_roots_invalid")


@pytest.mark.skipif(os.name != "posix", reason="local POSIX client fixture")
def test_root_conflicts_block_all_four_live_routes_before_transport(router):
    call, local, remote = router
    clients = remote.parent / "calls"
    initial = clients.read_bytes()
    outside = str(remote / "project-other")
    for domain, name, args in [
        (CLUSTER, "remote_run_shell", dict(command="pwd", workdir=outside)),
        (CLUSTER, "remote_scheduler", dict(scheduler_command="squeue", workdir=outside)),
        (TRANSFER, "remote_checksum", dict(location="remote", path=outside + "/output")),
        (TRANSFER, "remote_transfer_get", dict(remote_path=outside + "/output",
                                               allowed_local_root=str(local), local_path=str(local / "out"))),
    ]:
        blocked = call(domain, name, remote_root=str(remote / "project"), **args)
        assert blocked["status"] == "BLOCK" and blocked["side_effects_executed"] is False
        assert blocked["blockers"] == ["remote_path_outside_configured_root"]
    assert not (local / "out").exists() and initial == clients.read_bytes()


@pytest.mark.skipif(os.name != "posix", reason="local POSIX client fixture")
def test_project_root_remains_bounded_through_unified_mcp(router):
    call, local, remote = router
    nested = remote / "project"
    nested.mkdir()
    source = local / "helium.dat"
    source.write_bytes(b"helium\n")
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    for client in ("rsync", "rclone"):
        args = dict(remote_root=str(nested), source=str(source))
        if client == "rclone":
            args["subcommand"] = "copyto"
        for dest in ("/outside", str(remote / "project-other" / "helium.dat")):
            refused = call(TRANSFER, "remote_" + client, destination=f"fixture.invalid:{dest}", **args)
            assert refused["status"] == "BLOCK" and not refused.get("command_candidate")
        dest = nested / f"{client}.dat"
        _admitted(router, TRANSFER, "remote_" + client, destination=f"fixture.invalid:{dest}", **args)
        assert dest.read_bytes() == source.read_bytes()
        checksum = call(TRANSFER, "remote_gaussian_hash_check", path=str(dest), remote_root=str(nested))
        assert checksum["status"] == "ok", str(checksum["hash"])
        assert checksum["hash"]["stdout"].split()[0] == expected
    for domain, name, key in [
        (CLUSTER, "remote_gaussian_tail_log", "log_path"),
        (TRANSFER, "remote_gaussian_hash_check", "path"),
        (CLUSTER, "remote_cancel_own_gaussian_job", "remote_workdir"),
    ]:
        options = {"job_id": "123"} if name.startswith("remote_cancel") else {}
        blocked = call(domain, name, **{key: str(remote / "outside"), "remote_root": str(nested), **options})
        assert blocked["status"] == "BLOCK" and blocked["side_effects_executed"] is False


@pytest.mark.parametrize("client", ["rsync", "rclone"])
def test_explicit_root_without_a_default_keeps_the_target_reference(tmp_path, monkeypatch, client):
    transfer = load_mcp_module("mcp_transfer")
    paths = load_mcp_module("mcp_transfer_paths")
    monkeypatch.setattr(paths, "remote_project_root_for_target", lambda *a, **kw: (None, "remote_root_not_configured"))
    source = tmp_path / "log"
    source.write_bytes(b"isolated")
    target = "fixture.invalid"
    dest = target + ":/private/task/log"
    args = dict(target=target, source=str(source), destination=dest, remote_root="/private/task")
    if client == "rclone":
        args["subcommand"] = "copyto"
    fn = getattr(transfer, "remote_" + client)
    result = fn(args, process_executor=lambda **kw: pytest.fail("no ticket"))
    assert dest in result["command_candidate"]
    assert str(tmp_path / dest) not in result["command_candidate"]
    reversed_args = dict(args, source=dest, destination=str(source))
    result = fn(reversed_args, process_executor=lambda **kw: pytest.fail("no downloads"))
    assert result["blockers"] == ["generic_remote_read_requires_remote_transfer_get"]


@pytest.mark.parametrize("fault", ["timeout", "missing", "nonzero", "truncated", "duplicate", "ok"])
def test_gaussian_readback_must_be_complete_and_unique(fault):
    staging = load_mcp_module("mcp_gaussian_staging")
    digest = "f" * 64
    expected = [{"relative_path": "in.gjf", "byte_size": 123, "sha256": digest}]
    row = f"in.gjf\t123\t{digest}\n"
    result = dict(status="completed", exit_code=int(fault == "nonzero"), timed_out=fault == "timeout",
                  stdout_truncated=fault == "truncated", stdout=row * (2 if fault == "duplicate" else 1))
    _, blockers = staging._parse_gaussian_stage_readback(None if fault == "missing" else result, expected)
    assert bool(blockers) == (fault != "ok")


@pytest.mark.parametrize("fault", ["alias", "timeout", "wrong_ticket", "nonzero", "missing", "truncated"])
def test_archive_stops_before_pack_on_untrusted_probe(collector_case, monkeypatch, fault):
    c = collector_case
    vasp = c["engine"] == "vasp"
    module = load_mcp_module("mcp_vasp_archive_collection" if vasp else "mcp_artifact_collection")
    args = {**c["arguments"], "remote_root": "/synthetic"}

    def resolve(target, path, **kwargs):
        assert kwargs["remote_root"] == "/synthetic"
        if fault == "missing":
            return None
        return {"status": "completed", "path": "/synthetic/sibling" if fault == "alias" else path,
                "exit_code": int(fault == "nonzero"), "timed_out": fault == "timeout",
                "stdout_truncated": fault == "truncated"}

    monkeypatch.setattr(module, "resolve_remote_transfer_source", resolve)
    if vasp:
        scopes = ["/other"] if fault == "wrong_ticket" else ["/synthetic"]
        monkeypatch.setattr(module, "validate_remote_authorization",
                            lambda *a, **kw: {"status": "authorized", "path_scopes": scopes})
    elif fault == "wrong_ticket":
        monkeypatch.setattr(load_mcp_module("mcp_archive_collection"), "admit_remote_mutation",
                            lambda *a, **kw: ({"status": "BLOCK", "blockers": ["out_of_scope"]}, None))
    result = c["handler"](args)
    assert result["status"] == "BLOCK" and result["blockers"]
    assert not c["calls"] and not c["transfers"]


@pytest.mark.skipif(os.name != "posix", reason="local POSIX client fixture")
def test_archive_never_overwrites_an_existing_output(router):
    call, _, remote = router
    source = remote / "sample.gjf"
    source.write_bytes(b"data")
    archive = remote / "output.tgz"
    args = dict(workdir=str(remote), remote_root=str(remote), paths=[source.name], timeout_seconds=30,
                expected_outputs=[archive.name], archive_path=str(archive))
    candidate = call(TRANSFER, "remote_pack", **args)["command_candidate"]
    ticket = call("authorization", "authorization_create_ticket", target="fixture.invalid",
                  purpose="Test archive in " + str(remote), operator="fixture",
                  resource_budget="nodes<=1; ntasks<=1", walltime_budget="00:05:00",
                  allowed_commands=[candidate], expected_artifacts=[archive.name],
                  stop_condition=f"Stop outside {remote}")
    args["authorization_ticket_path"] = ticket["ticket_path"]
    first = call(TRANSFER, "remote_pack", **args)
    assert first["status"] == "completed", str((first.get("blockers"), first.get("stderr")))
    original = (archive.stat().st_mtime_ns, archive.read_bytes())
    source.write_bytes(b"modified")
    repeat = call(TRANSFER, "remote_pack", **args)
    assert repeat["status"] != "completed"
    assert original == (archive.stat().st_mtime_ns, archive.read_bytes())
    assert archive.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize("fault", ["ok", "empty", "truncated", "other", "malformed", "alias", "duplicate"])
def test_checksum_requires_one_complete_digest_for_the_requested_source(monkeypatch, fault):
    transfer = load_mcp_module("mcp_transfer")
    path = "/fixture/work/one.dat"
    other = "/fixture/work/two.dat"
    resolved = other if fault == "alias" else path
    monkeypatch.setattr(transfer, "resolve_remote_transfer_source",
                        lambda *a, **kw: {"status": "completed", "path": resolved})
    digest = "not-a-hash" if fault == "malformed" else "a" * 64
    row = f"{digest}  {other if fault == 'other' else path}\n"

    def execute(**kw):
        assert fault != "alias"
        return dict(status="completed", exit_code=0, stdout_truncated=fault == "truncated",
                    stdout="" if fault == "empty" else row * (2 if fault == "duplicate" else 1))

    result = transfer.remote_checksum(
        dict(location="remote", path=path, target="fixture.invalid", remote_root="/fixture"),
        process_executor=None, remote_executor=execute,
    )
    assert (result["status"] == "completed") == (fault == "ok")
