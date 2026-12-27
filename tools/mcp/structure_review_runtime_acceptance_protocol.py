from __future__ import annotations

import base64
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from typing import IO, Protocol

import anyio
from mcp.client.stdio import stdio_client

from mcp import ClientSession, StdioServerParameters

INSTALLED_MCP_TOOL_TIMEOUT = timedelta(seconds=300)
INSTALLED_MCP_SESSION_TIMEOUT = 360


class StructureReviewDeploymentError(RuntimeError):
    pass


class InstalledMcpAcceptancePlan(Protocol):
    task_id: str
    acceptance_scenario: str
    installation_root: Path
    acceptance_project_root: Path
    main_python_executable: Path
    package_names: tuple[str, ...]


def _installed_pythonpath(plan: InstalledMcpAcceptancePlan) -> str:
    roots = [
        plan.installation_root / "packages" / package_name / "src"
        for package_name in plan.package_names
    ]
    return os.pathsep.join(str(path) for path in (*roots, plan.installation_root))


def _run_installed_mcp_prepare_acceptance(
    plan: InstalledMcpAcceptancePlan,
    _materialized: object,
) -> dict[str, object]:
    if plan.acceptance_scenario == "ordered_neb_qualification":
        return anyio.run(_run_installed_neb_project_acceptance_session, plan)
    input_root = plan.acceptance_project_root / "tasks" / "installed-mcp-acceptance"
    input_root.mkdir(parents=True, exist_ok=False)
    poscar = input_root / "POSCAR"
    with poscar.open("xb") as stream:
        stream.write(b"Si\n1.0\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n")
    request_id = f"{plan.task_id.lower()}-installed-prepare-smoke"
    return anyio.run(_run_installed_mcp_acceptance_session, plan, poscar, request_id)


def _installed_mcp_server_parameters(
    plan: InstalledMcpAcceptancePlan,
) -> StdioServerParameters:
    return StdioServerParameters(
        command=str(plan.main_python_executable),
        args=[
            str(plan.installation_root / "tools" / "mcp" / "chem_mcp_server.py"),
        ],
        env={
            "CHEM_COMPUTE_INSTALL_ROOT": str(plan.installation_root),
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": _installed_pythonpath(plan),
        },
        cwd=plan.installation_root,
    )


def _installed_mcp_stderr_capture() -> IO[str]:
    return tempfile.TemporaryFile(mode="w+", encoding="utf-8")


async def _run_installed_mcp_acceptance_session(
    plan: InstalledMcpAcceptancePlan,
    poscar: Path,
    request_id: str,
) -> dict[str, object]:
    stage = "transport_open"
    subject_sha256 = sha256(poscar.read_bytes()).hexdigest()
    with _installed_mcp_stderr_capture() as stderr:
        try:
            with anyio.fail_after(INSTALLED_MCP_SESSION_TIMEOUT):
                async with stdio_client(
                    _installed_mcp_server_parameters(plan), errlog=stderr
                ) as streams:
                    async with ClientSession(
                        *streams,
                        read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                    ) as session:
                        stage = "session_initialize"
                        await session.initialize()
                        stage = "prepare_call"
                        prepare_result = await session.call_tool(
                            "chem_compute_call_tool",
                            {
                                "server": "structure",
                                "tool": "structure_review_prepare_vasp",
                                "arguments": {
                                    "request_id": request_id,
                                    "invocation_kind": "manual",
                                    "project_root": str(plan.acceptance_project_root),
                                    "review_subject_locator": str(poscar),
                                    "raw_source_locators": [str(poscar)],
                                },
                            },
                            read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                        )
                        stage = "prepare_decode"
                        prepare_response = {
                            "result": prepare_result.model_dump(
                                mode="json", by_alias=True, exclude_none=True
                            )
                        }
                        stage = "prepare_validate"
                        prepare_acceptance = _validate_installed_mcp_prepare_response(
                            prepare_response
                        )
                        if prepare_acceptance.get("request_id") != request_id:
                            raise StructureReviewDeploymentError("installed MCP request mismatch")
                        stage = "finalize_call"
                        finalize_result = await session.call_tool(
                            "chem_compute_call_tool",
                            {
                                "server": "structure",
                                "tool": "structure_review_finalize_vasp",
                                "arguments": {
                                    "project_root": str(plan.acceptance_project_root),
                                    "preparation_ref": prepare_acceptance["preparation_ref"],
                                    "reviewer_outputs": [
                                        {
                                            "reviewer_role": role,
                                            "outcome": "block",
                                            "findings": [],
                                            "limitations": [
                                                "installed transport acceptance only; no visual or scientific pass decision"
                                            ],
                                        }
                                        for role in (
                                            "visual_geometry_reviewer",
                                            "vasp_task_family_reviewer",
                                            "adversarial_consistency_reviewer",
                                        )
                                    ],
                                },
                            },
                            read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                        )
                        stage = "finalize_decode"
                        finalize_response = {
                            "result": finalize_result.model_dump(
                                mode="json", by_alias=True, exclude_none=True
                            )
                        }
                        stage = "finalize_validate"
                        finalize_acceptance = _validate_installed_mcp_finalize_response(
                            finalize_response,
                            prepared=prepare_acceptance,
                            request_id=request_id,
                            subject_sha256=subject_sha256,
                        )
                        if sha256(poscar.read_bytes()).hexdigest() != subject_sha256:
                            raise StructureReviewDeploymentError("acceptance subject changed")
        except StructureReviewDeploymentError:
            raise
        except Exception as exc:
            stderr.flush()
            stderr.seek(0)
            raise _installed_mcp_failure(
                stage=stage,
                exc=exc,
                stderr_text=stderr.read(),
            ) from exc
    return {
        "status": "pass",
        "request_id": request_id,
        "fresh_process_started": True,
        "prepare": prepare_acceptance,
        "finalize": finalize_acceptance,
        "acceptance_review_is_scientific_decision": False,
    }


@contextmanager
def _temporary_neb_drift(path: Path, expected: bytes) -> Iterator[bytes]:
    """Change only the single-use fixture copy, never an original or another writer's file."""
    if not expected or path.resolve(strict=True) != path or not path.is_file():
        raise StructureReviewDeploymentError("installed NEB drift path invalid")
    with path.open("r+b", buffering=0) as stream:
        identity = os.fstat(stream.fileno())
        if identity.st_nlink != 1 or stream.read() != expected:
            raise StructureReviewDeploymentError("installed NEB drift fixture mismatch")
        drifted = expected[:-1] + bytes([expected[-1] ^ 1])

        def check(content: bytes) -> None:
            stream.seek(0)
            if not os.path.samestat(identity, path.lstat()) or stream.read() != content:
                raise StructureReviewDeploymentError("installed NEB drift target changed")

        check(expected)
        stream.seek(-1, os.SEEK_END)
        stream.write(drifted[-1:])
        try:
            check(drifted)
            yield drifted
        finally:
            check(drifted)
            stream.seek(-1, os.SEEK_END)
            stream.write(expected[-1:])
            check(expected)


async def _run_installed_neb_project_acceptance_session(
    plan: InstalledMcpAcceptancePlan,
) -> dict[str, object]:
    stage = "transport_open"
    task_ref = {
        "ref_id": f"{plan.task_id.lower()}-installed-automatic-lifecycle",
        "ref_type": "calculation_task",
    }
    arguments = {
        "project_root": str(plan.acceptance_project_root),
        "task_ref": task_ref,
    }
    with _installed_mcp_stderr_capture() as stderr:
        try:
            with anyio.fail_after(INSTALLED_MCP_SESSION_TIMEOUT):
                async with stdio_client(
                    _installed_mcp_server_parameters(plan), errlog=stderr
                ) as streams:
                    async with ClientSession(
                        *streams,
                        read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                    ) as session:
                        stage = "session_initialize"
                        await session.initialize()
                        stage = "discovery_call"
                        discovery_result = await session.call_tool(
                            "chem_compute_list_tools",
                            {
                                "server": "vasp",
                                "tool": "vasp_neb_qualify_project",
                                "detail": "input",
                            },
                            read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                        )
                        discovery = _validate_installed_neb_project_discovery_response(
                            {
                                "result": discovery_result.model_dump(
                                    mode="json", by_alias=True, exclude_none=True
                                )
                            }
                        )

                        async def qualify(*, blocked: bool) -> dict[str, object]:
                            result = await session.call_tool(
                                "chem_compute_call_tool",
                                {
                                    "server": "vasp",
                                    "tool": "vasp_neb_qualify_project",
                                    "arguments": arguments,
                                },
                                read_timeout_seconds=INSTALLED_MCP_TOOL_TIMEOUT,
                            )
                            return _validate_installed_neb_project_qualification_response(
                                {
                                    "result": result.model_dump(
                                        mode="json", by_alias=True, exclude_none=True
                                    )
                                },
                                expect_blocked=blocked,
                                expected_task_ref=task_ref,
                            )

                        stage = "candidate_call"
                        candidate = await qualify(blocked=False)
                        stage = "drift_materialization"
                        drift_path = (
                            plan.acceptance_project_root
                            / "tasks"
                            / "installed-automatic-lifecycle"
                            / "01"
                            / "OSZICAR"
                        )
                        from chem_compute_vasp import neb_project_qualification as neb

                        fixtures = Path(neb.__file__).parent / "reference_fixtures"
                        original = (fixtures / "neb_project_qualification/01/OSZICAR").read_bytes()
                        with _temporary_neb_drift(drift_path, original) as drifted:
                            stage = "drift_call"
                            drift = await qualify(blocked=True)
                        stage = "restored_candidate_call"
                        if await qualify(blocked=False) != candidate:
                            raise StructureReviewDeploymentError("installed NEB replay mismatch")
        except StructureReviewDeploymentError:
            raise
        except Exception as exc:
            stderr.flush()
            stderr.seek(0)
            raise _installed_mcp_failure(
                stage=stage,
                exc=exc,
                stderr_text=stderr.read(),
            ) from exc
    return {
        "status": "pass",
        "fresh_process_started": True,
        "task_ref": task_ref,
        "discovery": discovery,
        "candidate": candidate,
        "drift": drift,
        "drift_relative_path": "tasks/installed-automatic-lifecycle/01/OSZICAR",
        "drift_before_sha256": sha256(original).hexdigest(),
        "drift_after_sha256": sha256(drifted).hexdigest(),
        "drift_restored": True,
        "candidate_replay_identical": True,
        "drift_size_unchanged": len(original) == len(drifted),
        "acceptance_review_is_scientific_decision": False,
    }


def _installed_mcp_failure(
    *,
    stage: str,
    exc: Exception,
    stderr_text: str,
) -> StructureReviewDeploymentError:
    exception_fingerprint = (f"{type(exc).__module__}.{type(exc).__qualname__}:{exc}").encode(
        "utf-8", errors="replace"
    )
    detail = _nested_deployment_error_detail(exc)
    detail_field = f" detail={detail}" if detail is not None else ""
    return StructureReviewDeploymentError(
        "installed MCP SDK acceptance failed: "
        f"stage={stage} "
        f"exception_type={type(exc).__name__} "
        f"exception_sha256={sha256(exception_fingerprint).hexdigest()} "
        f"stderr_sha256={sha256(stderr_text.encode('utf-8')).hexdigest()}"
        f"{detail_field}"
    )


def _nested_deployment_error_detail(exc: BaseException) -> str | None:
    if isinstance(exc, StructureReviewDeploymentError):
        return str(exc)
    if not isinstance(exc, BaseExceptionGroup):
        return None
    details = tuple(
        detail
        for nested in exc.exceptions
        if (detail := _nested_deployment_error_detail(nested)) is not None
    )
    if not details:
        return None
    return ";".join(dict.fromkeys(details))


def _require_non_authorizing_result(domain_result: Mapping[str, object]) -> None:
    boundary_fields = (
        "execution_authorized",
        "materialization_permitted",
        "runner_dispatch_permitted",
        "scientific_success",
        "claim_release_performed",
        "capability_promotion_performed",
    )
    if any(domain_result.get(field) is not False for field in boundary_fields):
        raise StructureReviewDeploymentError(
            "installed MCP acceptance crossed a prohibited authority boundary"
        )


def _evidence_id(ref: object, expected: str) -> str:
    if isinstance(ref, dict) and ref.get("ref_type") == expected:
        identifier = ref.get("ref_id")
        if isinstance(identifier, str) and identifier.strip():
            return identifier
    raise StructureReviewDeploymentError(f"installed MCP {expected} ref is invalid")


def _validate_installed_mcp_prepare_response(
    response: Mapping[str, object],
) -> dict[str, object]:
    router_payload, domain_result, content = _installed_mcp_domain_result(
        response,
        operation="prepare",
    )
    if domain_result.get("status") != "prepared_for_codex_review":
        raise StructureReviewDeploymentError("installed MCP prepare result status mismatch")
    _require_non_authorizing_result(domain_result)
    packet_digest = domain_result.get("review_packet_sha256")
    if not isinstance(packet_digest, str) or not re.fullmatch("[a-f0-9]{64}", packet_digest):
        raise StructureReviewDeploymentError("installed MCP packet digest is invalid")
    preparation_ref = domain_result.get("preparation_ref")
    _evidence_id(preparation_ref, "vasp_structure_review_preparation")
    reviewer_prompts = domain_result.get("reviewer_prompts")
    if not isinstance(reviewer_prompts, list):
        raise StructureReviewDeploymentError("installed MCP reviewer prompts are invalid")
    reviewer_roles = [
        item.get("reviewer_role") for item in reviewer_prompts if isinstance(item, dict)
    ]
    expected_roles = [
        "visual_geometry_reviewer",
        "vasp_task_family_reviewer",
        "adversarial_consistency_reviewer",
    ]
    if len(reviewer_prompts) != len(expected_roles) or reviewer_roles != expected_roles:
        raise StructureReviewDeploymentError("installed MCP reviewer roster mismatch")
    schema = domain_result.get("output_schema")
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise StructureReviewDeploymentError("installed MCP output schema is missing")
    image_rows = domain_result.get("images")
    if not isinstance(image_rows, list) or not image_rows:
        raise StructureReviewDeploymentError("installed MCP image bindings are missing")
    expected_bindings: dict[tuple[str, str], Mapping[str, object]] = {}
    artifact_ids: set[str] = set()
    for row in image_rows:
        if not isinstance(row, dict):
            raise StructureReviewDeploymentError("installed MCP image binding is invalid")
        backend_id = row.get("backend_id")
        view_id = row.get("view_id")
        if not isinstance(backend_id, str) or not isinstance(view_id, str):
            raise StructureReviewDeploymentError("installed MCP image binding is incomplete")
        key = (backend_id, view_id)
        if key in expected_bindings:
            raise StructureReviewDeploymentError("installed MCP image binding is duplicated")
        ref_id = _evidence_id(row.get("artifact_ref"), "rendered_view_manifest")
        if ref_id in artifact_ids:
            raise StructureReviewDeploymentError("installed MCP image ref is duplicated")
        artifact_ids.add(ref_id)
        expected_bindings[key] = row
    required_bindings = {
        (backend_id, view_id)
        for backend_id in ("ovito-tachyon", "ase-pyvista-vtk")
        for view_id in ("TOP", "SIDE-U", "SIDE-V", "OBLIQUE")
    }
    if set(expected_bindings) != required_bindings:
        raise StructureReviewDeploymentError("installed MCP image binding roster mismatch")

    image_content = [item for item in content[1:] if item.get("type") == "image"]
    if len(image_content) != len(expected_bindings):
        raise StructureReviewDeploymentError("installed MCP image content count mismatch")
    if len(content) != 1 + 2 * len(image_content):
        raise StructureReviewDeploymentError("installed MCP image caption count mismatch")
    from chem_compute_vasp.structure_review_rules import inspect_rgba_panel
    from PIL import Image

    observed_bindings: set[tuple[str, str]] = set()
    image_sha256s: list[str] = []
    for index, item in enumerate(image_content):
        metadata = item.get("_meta")
        if not isinstance(metadata, dict):
            raise StructureReviewDeploymentError("installed MCP image metadata is missing")
        key = (metadata.get("backend_id"), metadata.get("view_id"))
        if not all(isinstance(value, str) for value in key) or key not in expected_bindings:
            raise StructureReviewDeploymentError("installed MCP image metadata is unbound")
        if key in observed_bindings:
            raise StructureReviewDeploymentError("installed MCP image content is duplicated")
        data = item.get("data")
        if item.get("mimeType") != "image/png" or not isinstance(data, str):
            raise StructureReviewDeploymentError("installed MCP image content type is invalid")
        try:
            pixels = base64.b64decode(data, validate=True)
        except (ValueError, TypeError) as exc:
            raise StructureReviewDeploymentError(
                "installed MCP image content is not valid base64"
            ) from exc
        if not pixels.startswith(b"\x89PNG\r\n\x1a\n"):
            raise StructureReviewDeploymentError("installed MCP image is not a PNG")
        digest = sha256(pixels).hexdigest()
        expected = expected_bindings[key]
        caption = content[1 + 2 * index]
        label = f"backend={key[0]} view={key[1]}"
        ref = _evidence_id(expected.get("artifact_ref"), "rendered_view_manifest")
        full_label = f"{label} artifact_ref={ref} sha256={digest}"
        if (
            content[2 + 2 * index] is not item
            or caption.get("type") != "text"
            or caption.get("_meta") != expected
            or caption.get("text") not in (label, full_label)
        ):
            raise StructureReviewDeploymentError("installed MCP image caption mismatch")
        if (
            digest != expected.get("artifact_sha256")
            or expected.get("media_type") != "image/png"
            or metadata != expected
        ):
            raise StructureReviewDeploymentError("installed MCP image evidence mismatch")
        try:
            inspect_rgba_panel(pixels)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise StructureReviewDeploymentError("installed MCP panel is invalid") from exc
        observed_bindings.add(key)
        image_sha256s.append(digest)
    if "__mcp_content__" in json.dumps(router_payload, sort_keys=True):
        raise StructureReviewDeploymentError(
            "installed MCP image pixels leaked into structured content"
        )
    return {
        "status": "pass",
        "router_call_status": router_payload.get("call_status"),
        "router_result_status": router_payload.get("result_status"),
        "request_id": domain_result.get("request_id"),
        "image_bindings": sorted(
            (backend, view, row["artifact_ref"]["ref_id"], row["artifact_sha256"])
            for (backend, view), row in expected_bindings.items()
        ),
        "preparation_ref": preparation_ref,
        "review_packet_sha256": domain_result.get("review_packet_sha256"),
        "reviewer_roles": reviewer_roles,
        "image_count": len(image_content),
        "image_sha256s": sorted(image_sha256s),
        "pixels_outside_structured_content": True,
    }


def _validate_installed_mcp_finalize_response(
    response: Mapping[str, object],
    *,
    prepared: Mapping[str, object] | None = None,
    request_id: str | None = None,
    subject_sha256: str | None = None,
) -> dict[str, object]:
    _router_payload, domain_result, _content = _installed_mcp_domain_result(
        response,
        operation="finalize",
        allow_blockers=True,
    )
    if domain_result.get("status") != "ok" or domain_result.get("outcome") != "fail":
        raise StructureReviewDeploymentError(
            "installed MCP block reviews must reduce to a non-authorizing fail receipt"
        )
    receipt_ref = domain_result.get("review_receipt_ref")
    receipt_id = _evidence_id(receipt_ref, "structure_review_receipt")
    _require_non_authorizing_result(domain_result)
    if prepared is not None or "review_receipt" in domain_result:
        from chem_compute_core import StructureReviewReceipt, canonical_model_sha256

        try:
            receipt = StructureReviewReceipt.model_validate(domain_result.get("review_receipt"))
        except ValueError as exc:
            raise StructureReviewDeploymentError("installed MCP invalid receipt content") from exc
        resolved = receipt.resolved_request
        if (
            receipt.outcome.value != domain_result["outcome"]
            or resolved.request_id != domain_result.get("request_id")
            or list(receipt.blockers) != domain_result.get("blockers")
            or receipt_id
            != f"structure-review-evidence.structure_review_receipt.{canonical_model_sha256(receipt)}"
        ):
            raise StructureReviewDeploymentError("installed MCP receipt binding mismatch")
        if prepared is not None:
            reviews = [item.content for item in receipt.agent_review_evidence]
            bindings = sorted(
                (
                    item.content.backend_id,
                    view.view_id,
                    view.artifact_ref.ref_id,
                    view.artifact_sha256,
                )
                for item in receipt.render_backend_evidence
                for view in item.content.produced_views
            )
            if (
                resolved.request_id != request_id
                or resolved.review_subject_sha256 != subject_sha256
                or bindings != prepared["image_bindings"]
                or sorted(review.reviewer_role for review in reviews)
                != sorted(prepared["reviewer_roles"])
                or any(
                    review.review_packet_sha256 != prepared["review_packet_sha256"]
                    or review.outcome != "block"
                    for review in reviews
                )
            ):
                raise StructureReviewDeploymentError("installed MCP review packet mismatch")
    return {
        "status": "pass",
        "outcome": "fail",
        "review_receipt_ref": receipt_ref,
        "execution_authorized": False,
        "scientific_success": False,
        "capability_promotion_performed": False,
    }


def _validate_installed_neb_project_discovery_response(
    response: Mapping[str, object],
) -> dict[str, object]:
    discovery_payload, _content = _installed_mcp_payload(
        response,
        operation="NEB project discovery",
    )
    tools = discovery_payload.get("tools")
    if discovery_payload.get("status") != "ok" or not isinstance(tools, list):
        raise StructureReviewDeploymentError("installed NEB project discovery failed")
    tool = next(
        (
            row
            for row in tools
            if isinstance(row, dict) and row.get("name") == "vasp_neb_qualify_project"
        ),
        None,
    )
    if tool is None:
        raise StructureReviewDeploymentError("installed NEB project tool is missing")
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict) or schema.get("required") != [
        "project_root",
        "task_ref",
    ]:
        raise StructureReviewDeploymentError("installed NEB project tool schema mismatch")
    return {
        "status": "pass",
        "router_status": discovery_payload.get("status"),
        "server": discovery_payload.get("server"),
        "tool_count": discovery_payload.get("tool_count"),
        "tool": "vasp_neb_qualify_project",
        "required_arguments": schema.get("required"),
    }


def _validate_installed_neb_project_qualification_response(
    response: Mapping[str, object],
    *,
    expect_blocked: bool,
    expected_task_ref: Mapping[str, str] | None = None,
) -> dict[str, object]:
    router_payload, domain_result, _content = _installed_mcp_domain_result(
        response,
        operation="NEB project qualification",
        allow_blockers=expect_blocked,
    )
    expected_status = "blocked" if expect_blocked else "internal_review_candidate"
    if expected_task_ref is not None:
        from chem_compute_vasp.neb_project_qualification import VaspNebProjectQualificationResult

        if domain_result.get("task_ref") != expected_task_ref:
            raise StructureReviewDeploymentError("installed NEB project task mismatch")
        try:
            VaspNebProjectQualificationResult.model_validate(domain_result)
        except ValueError as exc:
            raise StructureReviewDeploymentError("installed NEB result evidence mismatch") from exc
    expected_router_status = "blocked" if expect_blocked else "ok"
    if (
        router_payload.get("status") != expected_router_status
        or router_payload.get("result_status") != expected_router_status
        or domain_result.get("status") != expected_status
    ):
        raise StructureReviewDeploymentError("installed NEB project qualification status mismatch")
    boundary_fields = (
        "scientific_success",
        "claim_release_performed",
        "capability_promotion_performed",
    )
    if any(domain_result.get(field) is not False for field in boundary_fields):
        raise StructureReviewDeploymentError(
            "installed NEB project qualification crossed an authority boundary"
        )
    blockers = domain_result.get("blockers")
    if expect_blocked:
        if not isinstance(blockers, list) or "neb_file_hash_mismatch" not in blockers:
            raise StructureReviewDeploymentError("installed NEB project drift blocker is missing")
        if domain_result.get("full_artifact_readback_verified") is not False:
            raise StructureReviewDeploymentError(
                "installed blocked NEB project reported artifact readback"
            )
    else:
        qualification = domain_result.get("qualification")
        if (
            blockers not in ([], ())
            or domain_result.get("full_artifact_readback_verified") is not True
            or not isinstance(qualification, dict)
            or qualification.get("qualification_ceiling") != "internal_review_candidate"
            or qualification.get("scientific_success") is not False
        ):
            raise StructureReviewDeploymentError(
                "installed NEB project candidate evidence mismatch"
            )
    return {
        "status": "pass",
        "router_status": router_payload.get("status"),
        "qualification_status": expected_status,
        "content_sha256": domain_result.get("content_sha256"),
        "blockers": blockers,
        "full_artifact_readback_verified": domain_result.get("full_artifact_readback_verified"),
        "scientific_success": False,
        "claim_release_performed": False,
        "capability_promotion_performed": False,
    }


def _installed_mcp_payload(
    response: Mapping[str, object],
    *,
    operation: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if "error" in response:
        raise StructureReviewDeploymentError(f"installed MCP {operation} returned a protocol error")
    result = response.get("result")
    if not isinstance(result, dict) or result.get("isError") is not False:
        raise StructureReviewDeploymentError(f"installed MCP {operation} result is invalid")
    raw_content = result.get("content")
    if not isinstance(raw_content, list) or not raw_content:
        raise StructureReviewDeploymentError(f"installed MCP {operation} content is missing")
    content = [item for item in raw_content if isinstance(item, dict)]
    if len(content) != len(raw_content) or content[0].get("type") != "text":
        raise StructureReviewDeploymentError(f"installed MCP {operation} content is invalid")
    summary = content[0].get("text")
    if not isinstance(summary, str):
        raise StructureReviewDeploymentError(f"installed MCP {operation} summary is invalid")
    try:
        router_payload = json.loads(summary)
    except json.JSONDecodeError as exc:
        raise StructureReviewDeploymentError(
            f"installed MCP {operation} summary is invalid JSON"
        ) from exc
    if not isinstance(router_payload, dict) or result.get("structuredContent") != router_payload:
        raise StructureReviewDeploymentError(
            f"installed MCP {operation} structured content mismatch"
        )
    return router_payload, content


def _installed_mcp_domain_result(
    response: Mapping[str, object],
    *,
    operation: str,
    allow_blockers: bool = False,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    router_payload, content = _installed_mcp_payload(response, operation=operation)
    if (
        router_payload.get("call_status") != "ok"
        or router_payload.get("error") is not None
        or router_payload.get("handler_executed", True) is not True
        or (
            operation in {"prepare", "finalize"}
            and any(router_payload.get(key) != "ok" for key in ("status", "result_status"))
        )
    ):
        raise StructureReviewDeploymentError(f"installed MCP {operation} router status mismatch")
    domain_result = router_payload.get("result")
    if not isinstance(domain_result, dict):
        raise StructureReviewDeploymentError(f"installed MCP {operation} domain result is missing")
    blockers = domain_result.get("blockers", [])
    if not isinstance(blockers, list):
        raise StructureReviewDeploymentError(f"installed MCP {operation} blockers are invalid")
    if not allow_blockers and blockers:
        raise StructureReviewDeploymentError(f"installed MCP {operation} blocked: {blockers}")
    return router_payload, domain_result, content


__all__ = [
    "INSTALLED_MCP_SESSION_TIMEOUT",
    "INSTALLED_MCP_TOOL_TIMEOUT",
    "StructureReviewDeploymentError",
    "_installed_mcp_failure",
    "_installed_mcp_server_parameters",
    "_installed_mcp_stderr_capture",
    "_installed_pythonpath",
    "_run_installed_mcp_prepare_acceptance",
    "_validate_installed_mcp_finalize_response",
    "_validate_installed_mcp_prepare_response",
    "_validate_installed_neb_project_discovery_response",
    "_validate_installed_neb_project_qualification_response",
]
