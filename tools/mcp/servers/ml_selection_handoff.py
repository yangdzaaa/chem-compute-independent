"""Bind a fresh ML selection to read-only canonical and VASP preview inputs."""

from hashlib import sha256
from pathlib import Path
from re import fullmatch
from typing import Annotated, Literal

from chem_compute_core.engine_worker import worker_local_directory
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.json_records import parse_json_record
from chem_compute_ml.matrix_regression import digest
from chem_compute_ml.ranking_archive import MlRankingSnapshot
from pydantic import BaseModel, ConfigDict, Field

from servers.authorization import AuthorizationTicketRootPolicyError, assert_no_reparse_path
from servers.ml_adsorption_table import StaticEnergy, _read_evidence, _RunIssue
from servers.ml_data import _check_dataset_paths, sha256_file
from servers.ml_reopen import (
    ProspectiveGuard,
    SavedRegression,
    _read_project_json,
    protect_prospective_round,
)


class DosRequestRef(BaseModel):
    """Project-local original DOS arguments. The retained selection plan is required."""

    model_config = ConfigDict(extra="forbid", strict=True, str_min_length=1)
    request_path: str
    expected_file_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class SelectionSource(BaseModel):
    """Preserve one original DOS directory with its unmodified sample evidence."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_min_length=1)
    workdir: str
    samples: Annotated[list[JsonDict], Field(min_length=1)] | DosRequestRef = Field(
        description="Original dos_batch.samples or project JSON input to sumo_band_dos_render in this workdir.",
    )


class EmtRound(BaseModel):
    """Archived training pair and the corresponding mixed-table feedback evidence."""

    model_config = SelectionSource.model_config
    before: SavedRegression
    after: SavedRegression
    feedback: SavedRegression


class EmtReuse(BaseModel):
    model_config = SelectionSource.model_config
    reuse_round: EmtRound


class EmtPartial(BaseModel):
    """Explicitly account for every unavailable label. Neither case frees a slot."""

    model_config = SelectionSource.model_config
    results: SavedRegression
    deferred: dict[str, Literal["missing", "quarantined"]] = Field(min_length=1)


class EmtResume(BaseModel):
    """Complete the original plan with only outstanding receipts, not another acquisition."""

    model_config = SelectionSource.model_config
    results: SavedRegression
    partial_round: EmtRound


class _PreviewSettings(BaseModel):
    model_config = SelectionSource.model_config
    workdir: str
    task_family: Literal["static", "relax"]
    periodic_boundary_flags: list[bool] = Field(min_length=3, max_length=3)
    kpoints: list[Annotated[int, Field(ge=1)]] = Field(min_length=3, max_length=3)
    incar_overrides: dict[str, str | int | float | bool] = Field(default_factory=dict)
    parameter_reasons: dict[str, str] = Field(default_factory=dict)


class StaticResults(BaseModel):
    """Pinned project-local vasprun.xml references keyed by selected sample ID."""

    model_config = SelectionSource.model_config
    evidence_kind: Literal["replay", "synthetic"]
    samples: dict[str, StaticEnergy] = Field(min_length=1, max_length=32)


class _ResolvedStaticResults(StaticResults):
    # A pinned lookup can legitimately find no usable files.
    samples: dict[str, StaticEnergy] = Field(max_length=32)


class RankedStaticResults(StaticResults):
    """Static results keyed by selected candidate, task_id equal to its original campaign_task_ref."""

    expected_handoff_sha256: str = Field(pattern="^[0-9a-f]{64}$")


class RankingSelection(BaseModel):
    """Recheck the archived family guard and imported POSCARs before static previews."""

    model_config = SelectionSource.model_config
    prospective_guard: ProspectiveGuard
    static_results: RankedStaticResults | None = None
    periodic_boundary_flags: list[bool] = Field(min_length=3, max_length=3)
    kpoints: list[Annotated[int, Field(ge=1)]] = Field(min_length=3, max_length=3)


class StreamSelection(_PreviewSettings):
    """Preview only the current stream page's pinned family selection."""

    expected_plan_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    static_results: StaticResults | None = None
    previous_selection: SavedRegression | None = Field(
        default=None, description="Pinned prior stream result. Recheck excluded static POSCARs for aliases, not labels.",
    )


class SelectionStructures(_PreviewSettings):
    """Reuse original DOS samples or the pinned mixed CSV. Preview only."""

    samples: Annotated[list[JsonDict], Field(min_length=1)] | DosRequestRef | Literal["mixed_csv"] = Field(
        description="Original DOS samples/request or mixed_csv for follow_up with a pinned plan and POSCARs.",
    )

    additional_sources: list[SelectionSource] = Field(
        default_factory=list,
        description="Further project-local DOS workdirs with samples. Multibatch previews rehash selected XML.",
    )
    emt_feedback: Literal["prepare"] | SavedRegression | EmtReuse | EmtPartial | EmtResume | None = Field(
        default=None, description="Mixed CSV only. Prepare local EMT calls or check pinned results by sample ID, or reuse an accepted round.",
    )
    expected_plan_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class _SelectionIssue(ValueError):
    """A failed binding with a stable, path-free message."""


def _workdir(project: Path, value: str) -> Path:
    root = Path(value)
    if not root.is_relative_to(project) or ".." in root.parts:
        raise _SelectionIssue("invalid_descriptor_workdir")
    return worker_local_directory(root, project_root=project)


def _saved_samples(
    project: Path, workdir: str, ref: DosRequestRef, remaining: int,
) -> tuple[list[JsonDict], JsonDict, int]:
    """A locator only: the plan, selected XML and structures remain independently checked."""
    path = Path(ref.request_path)
    if path.suffix.lower() != ".json":
        raise ValueError("saved_dos_request_requires_json")
    try:
        _check_dataset_paths(project, {ref.request_path})
        with path.open("rb") as stream:
            content = stream.read(remaining + 1)
    except (OSError, AuthorizationTicketRootPolicyError) as exc:
        raise ValueError("saved_dos_request_unavailable: check request_path or restore original project file") from exc
    if len(content) > remaining:
        raise ValueError("saved_dos_requests_exceed_32_mib")
    observed = sha256(content).hexdigest()
    if ref.expected_file_sha256 and observed != ref.expected_file_sha256:
        raise ValueError("saved_dos_request_digest_mismatch: restore original DOS request")
    try:
        raw = parse_json_record(content.decode("utf-8"))
        if raw.get("server") == "electronic-post" and raw.get("tool") == "sumo_band_dos_render":
            raw = raw["arguments"]
        samples = raw["dos_batch"]["samples"]
        if not isinstance(samples, list) or not samples or not all(isinstance(s, dict) for s in samples):
            raise ValueError("missing_dos_samples")
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError("saved_dos_request_requires_original_arguments_not_result") from exc
    if raw.get("workdir") != workdir:
        raise ValueError("saved_dos_workdir_mismatch: use the original DOS workdir")
    return samples, dict(request_path=ref.request_path, expected_file_sha256=observed), len(content)


def _xml_digest(project: Path, root: Path, source: JsonDict) -> str:
    # A matching POSCAR does not establish which batch's electronic state was
    # used. Compare the original bytes, without parsing or decompressing XML.
    path = root / source["path"]
    if (
        not path.is_relative_to(root) or path.name.upper().startswith("POTCAR")
        or not path.name.lower().endswith((".xml", ".xml.gz"))
    ):
        raise _SelectionIssue("invalid_descriptor_xml_path")
    _check_dataset_paths(project, {str(path)})
    stamp = path.stat()
    if not 0 < stamp.st_size <= 128_000_000:
        raise _SelectionIssue("invalid_descriptor_xml_size")
    observed = sha256_file(path)
    after = path.stat()
    if (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns,
    ):
        raise _SelectionIssue("descriptor_xml_changed")
    return observed


def _symbols(symbols: list[str], indices: list[int]) -> list[str]:
    if len(set(indices)) != len(indices) or any(type(i) is not int or not 1 <= i <= len(symbols) for i in indices):
        raise _SelectionIssue("invalid_atom_index")
    return [symbols[i - 1] for i in indices]


def _prepare(
    project: Path, root: Path, sample: JsonDict, source: JsonDict, data: JsonDict,
    choice: JsonDict, plan_sha: str, settings: JsonDict,
) -> JsonDict:
    # Use exactly the parser used by structure_prepare_canonical_package. No
    # format conversion, atom renumbering, path inference or POTCAR lookup.
    from servers.structure_poscar import parse_poscar

    key = choice["sample_id"]
    checks = data["source_checks"][key]
    evidence = sample["evidence"]["structure"]
    if (
        sample["task_id"] != choice["task_id"] or source["task_id"] != choice["task_id"]
        or sample["path"] != source["path"]
        or sample["source_sha256"].lower() != choice["source_sha256"].lower()
        or source["source_sha256"].lower() != choice["source_sha256"].lower()
        or checks["source_sha256_verified"] is not True or checks["structure"]["status"] != "matched"
    ):
        raise _SelectionIssue("descriptor_identity_mismatch")
    path = root / evidence["path"]
    if not path.is_relative_to(root):
        raise _SelectionIssue("outside_descriptor_directory")
    _check_dataset_paths(project, {str(path)})
    # Retain electronic_sources' attachment restrictions on the second read.
    if path.name.upper().startswith("POTCAR") or not 0 < path.stat().st_size <= 8_000_000:
        raise _SelectionIssue("invalid_local_attachment")
    structure = parse_poscar(path)
    sha = structure["source_poscar_sha256"]
    if sha != checks["structure"]["sha256"] or evidence.get("sha256", sha).lower() != sha:
        raise _SelectionIssue("structure_digest_mismatch")
    # The check covers resolved selections, not every optional site map
    # declared on a DOS sample (nor only the sites declared via a map).
    verified_sites = checks["structure"]["site_atoms"]
    symbols = structure["atom_symbols"]
    metadata = data["sample_metadata"][key]
    resolved: dict[str, list[int]] = {}
    for site in source["resolved_sites"]:
        if site["atoms"]:
            if _symbols(symbols, site["atoms"]) != site["species"]:
                raise _SelectionIssue("site_atom_mismatch")
            if resolved.setdefault(site["site"], site["atoms"]) != site["atoms"]:
                raise _SelectionIssue("site_indices_mismatch")
    if resolved != verified_sites:
        raise _SelectionIssue("site_indices_mismatch")
    if metadata.get("atoms"):
        observed = _symbols(symbols, metadata["atoms"])
        if observed != metadata["species"] or observed != metadata["ordered_elements"]:
            raise _SelectionIssue("adsorbate_atom_mismatch")

    return dict(
        selection=choice, structure_sha256=sha, atom_order_sha256=digest(symbols),
        atom_count=len(symbols), selective_dynamics=structure["selective_dynamics"],
        site_atoms=resolved, metadata=metadata, descriptor_method=source["method"],
        resolved_sites=source["resolved_sites"],
        descriptor_task_verified=(
            checks.get("task_identity_verified") is True and source.get("task_id_verified") is True
        ),
        **_preview_calls(project, path, key, sha, plan_sha, settings),
    )


def _preview_calls(
    project: Path, path: Path, key: str, sha: str, plan_sha: str, settings: JsonDict,
) -> JsonDict:
    stem = project / "selection-preview" / plan_sha / digest([key, sha, settings])
    assert_no_reparse_path(project, stem)
    canonical = dict(
        structure_path=str(path), task_family=settings["task_family"],
        source_record=dict(raw_hash="sha256:" + sha, content_format="poscar"),
    )
    preview = dict(
        **settings, poscar_path=str(path), expected_structure_sha256=sha, workdir=str(stem),
        write=False, defer_potcar=True, prefer_vaspkit=False,
    )
    return dict(
        canonical_call=dict(server="structure", tool="structure_prepare_canonical_package", arguments=canonical),
        preview_call=dict(server="vasp", tool="vasp_input_bundle_compile", arguments=preview),
    )


def _mixed_preview(
    project: Path, plan: JsonDict, options: SelectionStructures, settings: JsonDict,
) -> JsonDict:
    """Only the freshly recomputed, hash-pinned shortlist may supply file references."""
    if not options.expected_plan_sha256 or options.additional_sources:
        raise ValueError("mixed_csv_requires_expected_plan_sha256_and_single_workdir")
    if plan["status"] != "review_only" or not plan["selected"]:
        raise ValueError("mixed_csv_requires_nonempty_follow_up")
    return _poscar_preview(project, plan, options.workdir, settings, "mixed_csv")


def stream_selected_structures(project: Path, page: JsonDict, options: StreamSelection) -> JsonDict:
    """Use only the selection replayed from the same pinned pool and ranking."""
    plan = page.get("follow_up")
    if not plan or plan["status"] != "review_only" or not plan["selected"]:
        raise ValueError("stream_requires_nonempty_follow_up")
    if options.expected_plan_sha256 != plan["plan_sha256"]:
        raise ValueError("selected_structure_plan_mismatch")
    settings = options.model_dump(
        exclude={"workdir", "expected_plan_sha256", "static_results", "previous_selection"}, exclude_unset=True,
    )
    bound = dict(plan, pool_sha256=page["pool_sha256"], model_sha256=page["model_sha256"])
    owners: dict[str, str] = {}
    if options.previous_selection:
        # Replay the original attachment checks with today's preview settings. Never
        # accept caller-supplied fingerprints or propagate a previous energy.
        old = _read_project_json(project, options.previous_selection).get("selection_structures", {})
        items = old.get("items", {})
        if (options.task_family != "static" or not all(options.periodic_boundary_flags)
                or options.incar_overrides or not items or len(items) > 32
                or not fullmatch("[a-f0-9]{64}", old.get("plan_sha256", ""))
                or old.get("pool_sha256") != bound["pool_sha256"]
                or old.get("model_sha256") != bound["model_sha256"]
                or not items.keys() <= set(plan["exclude_sample_ids"])
                or old.get("handoff_sha256") != digest({k: v for k, v in old.items() if k != "handoff_sha256"})):
            raise ValueError("previous_selection_requires_excluded_static_page")
        prior = dict(bound, plan_sha256=old["plan_sha256"], selected=[v["selection"] for v in items.values()])
        checked = _poscar_preview(project, prior, options.workdir, settings, "stream", owners)
        if checked["items"] != items or len(owners) != len(items):
            raise ValueError("previous_selection_geometry_or_settings_changed")
        bound["previous_handoff_sha256"] = old["handoff_sha256"]
    return _poscar_preview(project, bound, options.workdir, settings, "stream", owners)


def stream_static_observations(
    project: Path, binding: JsonDict, options: _PreviewSettings, results: StaticResults,
) -> JsonDict:
    """Review same-geometry single points, never relabel a low-fidelity model in place."""
    from chem_compute_vasp.electronic_descriptors import unchanged, verified_file

    items = binding["items"]
    blocked = dict(binding["blocked"])
    if options.task_family != "static" or not results.samples.keys() <= items.keys() | blocked.keys():
        raise ValueError("stream_static_requires_selected_static_tasks")
    observations = {}
    remaining = 512_000_000
    for key, item in items.items():
        ref = results.samples.get(key)
        if not ref or ref.task_id != item["selection"]["task_id"]:
            blocked[key] = "missing_static_result" if not ref else "static_task_mismatch"
            continue
        try:
            xml = project / ref.path
            if xml.suffix.lower() != ".xml" or xml.name.upper().startswith("POTCAR"):
                raise _SelectionIssue("static_xml_required")
            _check_dataset_paths(project, {str(xml)})
            size = xml.stat().st_size
            if not 0 < size <= min(remaining, 128_000_000):
                raise _SelectionIssue("static_xml_size_limit")
            remaining -= size
            try:
                pin = verified_file(project, ref.model_dump(), size)
            except ValueError as exc:
                raise _SelectionIssue("static_xml_digest_mismatch") from exc
            source = item["canonical_call"]["arguments"]["structure_path"]
            _check_dataset_paths(project, {source})
            with Path(source).open("rb") as file:
                poscar = file.read(8_000_001)
            if sha256(poscar).hexdigest() != item["structure_sha256"]:
                raise _SelectionIssue("structure_digest_mismatch")
            try:
                run = _read_evidence(xml, relaxation=False, expected_poscar=poscar)
                unchanged([pin])
            except _RunIssue as exc:
                raise _SelectionIssue(str(exc)) from exc
            except ImportError as exc:
                raise _SelectionIssue("static_xml_parser_unavailable") from exc
            except Exception as exc:
                raise _SelectionIssue("static_xml_unusable") from exc
            if not run["electronic_converged"] or not run["ionic_converged"] or run["total_ev"] is None:
                raise _SelectionIssue("static_energy_or_convergence_missing")
            if run["method_issues"] or run["electrons"] is None:
                raise _SelectionIssue("static_method_unverified")
            if run["method"]["kpoints"] != ["Gamma", options.kpoints, [0, 0, 0]]:
                raise _SelectionIssue("static_kpoints_mismatch")
            context = {k: run[k] for k in ("method", "potential_titles", "corrections", "electrons")}
            observations[key] = dict(
                sample_id=key, task_id=ref.task_id, structure_sha256=item["structure_sha256"],
                candidate_source_sha256=item["selection"]["source_sha256"],
                xml_sha256=ref.source_sha256, total_ev=run["total_ev"],
                settings_hash=digest(context), context=context,
            )
        except _SelectionIssue as exc:
            blocked[key] = str(exc)
        except (OSError, AuthorizationTicketRootPolicyError):
            blocked[key] = "static_source_unavailable"
    report = dict(
        handoff_sha256=binding["handoff_sha256"], evidence_kind=results.evidence_kind,
        target=dict(name="total_energy", unit="eV/cell", source="vasp.final_energy.v1"),
        observations=observations, blocked=blocked, training_performed=False, review_only=True,
        scope="Vasprun.final_energy on selected fixed geometry. Declared task IDs, not authenticated runs. "
              "Check actual method and references before separate training. Never substitute for ASE EMT.",
    )
    return dict(report, report_sha256=digest(report))


class ValidationFollowUp(BaseModel):
    """One remaining slot buys one static check. Do not recount prior spend or reservations."""

    model_config = SelectionSource.model_config
    remaining_slots: int = Field(ge=0, le=32)
    unavailable: dict[str, Literal["reserved", "running", "completed", "failed", "excluded"]] | Literal["project_tasks"]


def _validation_task_lookup(project: Path, rows: JsonDict) -> JsonDict:
    """Project records can prevent duplicate work, not supply labels or certify settings."""
    from chem_compute_ops.project_task_store import read_task_authority_page
    from chem_compute_ops.task_record_storage import task_record_ref

    page = read_task_authority_page(dict(project_root=str(project), engine="vasp"), limit=999)
    if page["has_more"]:
        raise ValueError("validation_project_tasks_truncated_use_reviewed_map")
    by_hash: JsonDict = {}
    unbound = []
    for entry in page["entries"]:
        task = entry["payload"]
        if task.get("task_family") != "static":
            continue
        pin = task.get("input_identity", {}).get("POSCAR", {}).get("sha256")
        evidence = {k: task.get(k) for k in (
            "task_id", "event_id", "status", "lifecycle_stage", "submission_uncertain", "scheduler_terminal_confirmed"
        )}
        if (task.get("action") == "collect" and task.get("event_id") and task.get("project_root_sha256")
                and task.get("output_identity", {}).get("vasprun.xml")):
            evidence["result_ref"] = task_record_ref(task)
        if not pin:
            unbound.append(evidence)
            continue
        by_hash.setdefault(pin, []).append(dict(evidence, structure_sha256=pin))
    matches, unavailable = {}, {}
    for key, row in rows.items():
        tasks = by_hash.get(row.get("structure_sha256"))
        if not tasks:
            continue
        matches[key] = tasks
        state = "excluded"
        if len(tasks) == 1 and not tasks[0]["submission_uncertain"]:
            stage = tasks[0]["lifecycle_stage"]
            if stage == "running":
                state = "running"
            elif stage in ("completed", "failed") and tasks[0]["scheduler_terminal_confirmed"]:
                state = stage
            elif stage in ("prepared", "submitted"):
                state = "reserved"
        unavailable[key] = state
    return dict(unavailable=unavailable, matches=matches, unbound=unbound,
                scope="Registered static tasks by exact POSCAR bytes only. Not live status, settings or label proof.")


def _validation_follow_up(project: Path, screen: JsonDict, report: JsonDict, budget: ValidationFollowUp) -> JsonDict:
    """Keep adaptive checks separate from the frozen probability sample."""
    from chem_compute_ml.candidate_eligibility import reference_exclusion
    from chem_compute_ml.mlip_comparison import screen_static_preview_calls

    audit = report["audit"]
    rows = {r["candidate_id"]: r for r in screen["candidates"]}
    lookup = _validation_task_lookup(project, rows) if budget.unavailable == "project_tasks" else None
    unavailable = lookup["unavailable"] if lookup else budget.unavailable
    if not unavailable.keys() <= rows.keys():
        raise ValueError("unknown_validation_candidate")
    # An unusable return needs human review, not another automatic charge.
    excluded = set(unavailable) | {
        key for key in rows if rows[key].get("valid") or report["blocked"].get(key) not in (None, "missing_static_result")
    }
    used = {rows[key].get("structure_sha256") for key in excluded}
    missed = report["observed_top_k_outside_kept"]

    def stratum(key: str):
        row = rows[key]
        return row.get("stratum"), row.get("first_rejected_stage") if "selection_stages" in screen else None

    pending = audit["missing_planned_validation_ids"]
    if pending:
        purpose = "complete_frozen_draw"
        pool = pending
    else:
        purpose = "targeted_miss_review"
        strata = {stratum(key) for key in missed}
        pool = [key for key in audit["unvalidated_ids"] if not rows[key]["kept"] and stratum(key) in strata]
    if lookup and lookup["unbound"]:
        purpose, pool = "reconcile_unbound_tasks", []
    selected = []
    for key in sorted(pool, key=lambda k: digest([audit["design_sha256"], k])):
        if len(selected) >= budget.remaining_slots or not audit["validated"]:
            break
        row = rows[key]
        sha = row.get("structure_sha256")
        if key in excluded or not sha or sha in used or "duplicate_of" in row or reference_exclusion(row):
            continue
        selected.append(key)
        used.add(sha)
    calls = screen_static_preview_calls(screen, audit["design_sha256"], selected)
    return dict(
        purpose=purpose if audit["validated"] else "no_usable_labels",
        design_sha256=audit["design_sha256"], budget=budget.model_dump(),
        **({"project_tasks": lookup} if lookup else {}),
        remaining_after_plan=budget.remaining_slots - len(selected), static_preview_calls=calls,
        selected=[dict(candidate_id=k, stratum=stratum(k)[0], first_rejected_stage=stratum(k)[1],
                       triggered_by=[m for m in missed if stratum(m) == stratum(k)] if not pending else [])
                  for k in selected],
        scope="Validation only; deterministic tie order, not predicted merit. Verify unregistered or changed inputs separately. "
              "Keep targeted follow-ups outside the frozen draw estimates and training.",
    )


class ProjectStaticResults(BaseModel):
    """Use specific retained collection events, never 'latest' task references."""

    model_config = SelectionSource.model_config
    evidence_kind: Literal["replay", "synthetic"]
    result_refs: dict[str, str] = Field(max_length=32)


def _collected_static_xml(project: Path, ref: str, structure_sha256: str) -> StaticEnergy:
    from chem_compute_ops.output_identity import verify_collection_file_claims
    from chem_compute_ops.project_task_store import result_output_key, selected_result_events
    from chem_compute_ops.task_record_storage import (
        incomplete_collection_names,
        matching_vasp_collection,
    )

    record, = selected_result_events(dict(project_root=str(project), result_refs=[ref]))
    if not structure_sha256 or record.get("input_identity", {}).get("POSCAR", {}).get("sha256") != structure_sha256:
        raise _SelectionIssue("project_static_poscar_mismatch")
    collection = matching_vasp_collection(record)
    name = "vasprun.xml"
    fact = record.get("output_identity", {}).get(name)
    if (record["context"].get("task_family") != "static" or record.get("action") != "collect"
            or record.get("status") not in {"collected", "ok"} or record.get("submission_uncertain")
            or not record.get("scheduler_terminal_confirmed") or record.get("blockers")
            or not result_output_key(record) or incomplete_collection_names(record)
            or collection.get("collection_status") != "completed" or not collection.get("local_dir")
            or not isinstance(collection.get("local_dir"), str)
            or name not in (collection.get("expected") or [])
            or any(collection.get(k) for k in ("missing", "empty", "unverified", "blockers"))
            or not fact or not fact.get("bytes")):
        raise _SelectionIssue("project_static_collection_unverified")
    rows = [a for a in collection.get("artifacts") or [] if isinstance(a, dict) and a.get("name") == name]
    if len(rows) != 1:
        raise _SelectionIssue("project_static_manifest_unverified")
    local = project / collection["local_dir"]
    verify_collection_file_claims(rows[0], project_root=project, local_dir=local,
                                  remote_workdir=collection["remote_workdir"],
                                  sha256=fact["sha256"], size=fact["bytes"])
    path = local / name
    _check_dataset_paths(project, {str(path)})
    if path.stat().st_size != fact["bytes"]:
        raise _SelectionIssue("project_static_size_mismatch")
    # The ordinary static reader reopens and hashes the actual bytes before parsing.
    return StaticEnergy(task_id=record["task_id"], path=str(path.relative_to(project)), source_sha256=fact["sha256"])


class ScreenStaticResults(BaseModel):
    """Read back one pinned, initially unlabelled MLIP validation draw."""

    model_config = SelectionSource.model_config
    operation: Literal["screen_static_results_v1"]
    screen_request: SavedRegression
    static_results: StaticResults | ProjectStaticResults
    expected_settings_hash: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    confirmed_valid_ids: list[str] = Field(default_factory=list, max_length=32)
    validation_follow_up: ValidationFollowUp | None = None


def _miss_relaxation_preview(
    project: Path, screen: JsonDict, key: str, candidate: JsonDict, observation: JsonDict,
    xml: StaticEnergy, event_ref: str | None, screen_pin: str, evidence_kind: str,
) -> JsonDict:
    """Carry a verified static challenger into a separate, read-only geometry review."""
    source = dict(observation, path=xml.path, result_ref=event_ref, evidence_kind=evidence_kind,
                  energy_unit="eV/cell", energy_reference="vasp.final_energy.v1")
    frozen = screen["static_preview"]
    method = source["context"]["method"]
    # Do not transplant ionic tags, restarts, charge or magnetic initializations.
    overrides = {k: method[k] for k in ("ENCUT", "EDIFF", "ISMEAR", "SIGMA", "IVDW", "ISPIN")
                 if type(method.get(k)) in (int, float)}
    settings = dict(task_family="relax", kpoints=frozen["kpoints"],
                    periodic_boundary_flags=frozen["periodic_boundary_flags"], incar_overrides=overrides,
                    parameter_reasons={k: "沿用已核对的同构型静态计算值。仅供弛豫预审。" for k in overrides})
    plan = dict(candidate_id=key, model_version=screen["model_version"], ml_ev=candidate.get("ml_ev"),
                design_sha256=screen["expected_design_sha256"], screen_sha256=screen_pin,
                static_source=source)
    calls = _preview_calls(project, project / frozen["poscar_paths"][key], key,
                           source["structure_sha256"], digest(plan), settings)
    return dict(**plan, preview_call=calls["preview_call"], relaxation_performed=False, submission_requested=False,
                scope="Observed subset only. Original geometry and static energy, not a relaxed endpoint. "
                      "Only axes, mesh and listed overrides carried forward. Review full method, charge, spin, "
                      "POTCAR and constraints before separate preparation. Reopen this screen to recheck XML.")


def screen_static_results(project: Path, request: ScreenStaticResults) -> JsonDict:
    from collections import Counter

    from chem_compute_ml.candidate_eligibility import reference_exclusion
    from chem_compute_ml.dft_validation import screening, top_k_with_ties
    from chem_compute_ml.mlip_comparison import mlip_compare_model_agreement

    raw = _read_project_json(project, request.screen_request)
    if (not isinstance(raw, dict) or set(raw) != {"result_rows", "screens"} or raw["result_rows"] != []
            or not isinstance(raw["screens"], list) or len(raw["screens"]) != 1):
        raise ValueError("one_saved_screen_request_required")
    replay = mlip_compare_model_agreement(raw)
    if not replay.get("screens"):
        raise ValueError("screen_replay_failed:" + str(replay.get("blockers")))
    plan = replay["screens"][0]
    screen = raw["screens"][0]
    rows = {row["candidate_id"]: row for row in screen["candidates"]}
    if ("static_preview_calls" not in plan or screen["static_preview"]["project_root"] != str(project)
            or any(row.get("valid") is not None or row.get("dft_ev") is not None for row in rows.values())):
        raise ValueError("original_unlabelled_project_static_draw_required")
    # The static reader produces only Vasprun.final_energy, not adsorption
    # energies or referenced deltas declared by other screen workflows.
    if any(row.get("energy_kind", "total_energy") != "total_energy"
           or row.get("energy_reference", "vasp.final_energy.v1") != "vasp.final_energy.v1"
           for row in (screen, *rows.values())):
        raise ValueError("screen_requires_static_total_energy")
    calls = plan["static_preview_calls"]
    results = request.static_results
    retained = isinstance(results, ProjectStaticResults)
    refs = results.result_refs if retained else results.samples
    confirmed = set(request.confirmed_valid_ids)
    if not confirmed <= refs.keys() or not refs.keys() <= calls.keys():
        raise ValueError("results_require_selected_screen_candidates")
    items, rejected, samples = {}, {}, {}
    for key, call in calls.items():
        args = call["arguments"]
        task_id = key
        if retained and key in refs:
            try:
                samples[key] = _collected_static_xml(project, refs[key], args["expected_structure_sha256"])
            except _SelectionIssue as exc:
                rejected[key] = str(exc)
                continue
            except (OSError, ValueError, AuthorizationTicketRootPolicyError):
                rejected[key] = "project_static_event_or_manifest_unverified"
                continue
            task_id = samples[key].task_id
        items[key] = dict(
            selection=dict(task_id=task_id, source_sha256=rows[key].get("source_sha256")),
            structure_sha256=args["expected_structure_sha256"],
            canonical_call=dict(arguments=dict(structure_path=args["poscar_path"])),
        )
    binding = dict(items=items, blocked=rejected, handoff_sha256=request.screen_request.expected_file_sha256)
    options = _PreviewSettings(workdir=str(project), task_family="static",
                               periodic_boundary_flags=screen["static_preview"]["periodic_boundary_flags"],
                               kpoints=screen["static_preview"]["kpoints"])
    if retained:
        results = _ResolvedStaticResults(evidence_kind=results.evidence_kind, samples=samples)
    parsed = stream_static_observations(project, binding, options, results)
    blocked = dict(parsed["blocked"])
    counts = Counter(row["xml_sha256"] for row in parsed["observations"].values())
    energies = {}
    for key, label in parsed["observations"].items():
        if reason := reference_exclusion(rows[key]):
            blocked[key] = reason
        elif counts[label["xml_sha256"]] > 1:
            blocked[key] = "static_label_duplicate_xml"
        elif not request.expected_settings_hash:
            blocked[key] = "review_static_settings_hash"
        elif request.expected_settings_hash != label["settings_hash"]:
            blocked[key] = "static_label_settings_mismatch"
        elif key not in confirmed:
            blocked[key] = "screen_validity_not_confirmed"
        else:
            energies[key] = label["total_ev"]
            rows[key].update(valid=True, dft_ev=label["total_ev"])
    audit = screening(screen)
    if audit.get("energy_conflict_count"):
        raise ValueError("incompatible_screen_energy_convention")
    observed = top_k_with_ties(energies, screen["k"], screen["degeneracy_ev"])
    result = dict(
        static_observations=parsed, blocked=blocked, expected_settings_hash=request.expected_settings_hash,
        candidates=list(rows.values()), audit=audit, validity_rule=screen["validity_rule"],
        observed_top_k_outside_kept=sorted(key for key in observed if not rows[key]["kept"]),
        review_only=True, training_performed=False,
        **({"result_refs": refs} if retained else {}),
        scope="Observed subset only, not full-pool recall. Caller confirms validity against the frozen rule. "
              "Only result_refs bind project events; XML identity and geometry do not authenticate execution.",
    )
    result["observed_miss_relaxation_previews"] = {
        key: _miss_relaxation_preview(
            project, screen, key, rows[key], parsed["observations"][key], results.samples[key],
            refs[key] if retained else None, request.screen_request.expected_file_sha256, results.evidence_kind,
        )
        for key in result["observed_top_k_outside_kept"]
    }
    if request.validation_follow_up:
        result["validation_follow_up"] = _validation_follow_up(project, screen, result, request.validation_follow_up)
    return result


def ranked_structures(
    project: Path, snapshot: MlRankingSnapshot, snapshot_sha256: str, options: RankingSelection,
) -> JsonDict:
    """After snapshot replay, project only eligible, file-backed proposals. Never refill a blocked slot."""
    request, bridge = snapshot.request, snapshot.bridge
    budget, decision = request.round_budget, bridge.round_decision
    if (not request.candidate_predictions or not budget or not decision or decision.stop_reason
            or not bridge.active_learning_rank_ready or not bridge.campaign_task_proposals):
        raise ValueError("ranking_preview_requires_imported_budgeted_selection")
    checked, review = protect_prospective_round(project, options.prospective_guard.model_dump(), request)
    if checked.round_budget != budget or set(checked.source_refs) != set(request.source_refs):
        raise ValueError("ranking_preview_requires_matching_prospective_guard")
    records = {r["sample_id"]: r for r in review["records"]}
    reserved = {r["candidate_family"] for r in records.values() if r["parent_id"] in budget.held_out_parent_refs}
    selected = []
    for proposal in bridge.campaign_task_proposals:
        key = proposal.candidate_ref
        provenance = proposal.prediction_provenance
        binding = provenance.candidate_prediction_binding if provenance else None
        if not binding or binding.candidate.candidate_ref != key:
            raise ValueError("ranking_preview_requires_candidate_binding")
        refs = binding.candidate.identity_refs
        selected.append(dict(
            sample_id=key, parent_id=budget.candidates[key].parent_ref, cost=budget.candidates[key].cost,
            element=records[key]["element"], candidate_row_sha256=binding.candidate.candidate_row_sha256,
            candidate_family=records[key]["candidate_family"], linked_partitions=records[key]["linked_partitions"],
            poscar_path=refs.get("poscar_path"), structure_sha256=refs.get("structure_sha256"),
            rank=proposal.rank, selection_score=proposal.selection_score, uncertainty=proposal.uncertainty,
            rationale=proposal.selection_rationale, required_next_actions=proposal.required_next_actions,
        ))
    source = request.candidate_predictions.request
    plan = dict(selected=selected, plan_sha256=snapshot_sha256, pool_sha256=source.pool_artifact.sha256,
                artifact_sha256=source.evaluation_receipt.request.model_artifact.sha256)
    settings = dict(task_family="static", **options.model_dump(exclude={"prospective_guard", "static_results"}))
    return _poscar_preview(project, plan, str(project), settings, "ranking", ranking_context=dict(
        decision=decision.model_dump(mode="json"), acquisition_function=request.acquisition_function,
        score_unit=source.score_unit, target_unit=source.target_unit,
        objective=budget.objective.model_dump(mode="json") if budget.objective else None,
        prediction_sha256=source.prediction_artifact.sha256, review_ref=review["candidate_pool_ref"],
        excluded={key: dict(candidate_family=records[key]["candidate_family"],
                            linked_partitions=records[key]["linked_partitions"], purpose=records[key]["purpose"],
                            reserved_family=records[key]["candidate_family"] in reserved)
                  for key in budget.exclude_candidates},
    ))


def ranked_static_observations(
    project: Path, snapshot: MlRankingSnapshot, binding: JsonDict, options: RankingSelection,
) -> JsonDict:
    """Compare only selected, same-context final energies. This is not a holdout."""
    from collections import Counter

    from chem_compute_ml.dataset_ops import _read_csv_rows
    from chem_compute_ml.prediction_evaluation import _bounded_read

    results = options.static_results
    imported = snapshot.request.candidate_predictions
    if not results or not imported or results.expected_handoff_sha256 != binding["handoff_sha256"]:
        raise ValueError("ranking_static_requires_matching_handoff")
    tasks = {p.candidate_ref: p.campaign_task_ref for p in snapshot.bridge.campaign_task_proposals}
    items = {
        key: dict(item, selection=dict(task_id=tasks[key], source_sha256=None))
        for key, item in binding["items"].items()
    }
    settings = _PreviewSettings(workdir=str(project), task_family="static",
                                periodic_boundary_flags=options.periodic_boundary_flags, kpoints=options.kpoints)
    report = stream_static_observations(project, dict(binding, items=items), settings, results)
    source = imported.request
    evaluation = source.evaluation_receipt.request
    dataset = evaluation.dataset_snapshot
    target = report["target"]
    # The frozen prediction dataset, never the prospective guard's unrelated
    # label table, must supply the reference and method before subtraction.
    path = dataset.source_hashes[0].source_path
    _check_dataset_paths(project, {path})
    raw = _bounded_read(Path(path), evaluation.max_dataset_bytes)
    if sha256(raw).hexdigest() != dataset.content_hash:
        raise ValueError("ranking_static_dataset_changed")
    rows, _ = _read_csv_rows(raw)
    contexts = {(r.get("target_unit"), r.get("reference"), r.get("settings_hash"))
                for r in rows if r[dataset.split_strategy.split_column].strip() == "train"}
    known = {r["source_sha256"].lower() for r in rows if r.get("source_sha256")}
    predictions = {p.candidate_ref: p for p in imported.candidate_scores}
    counts = Counter(r["xml_sha256"] for r in report["observations"].values())
    compared, blocked = {}, dict(report["blocked"])
    for key, row in report["observations"].items():
        if source.target_unit != target["unit"] or dataset.feature_recipe.target_column != target["name"]:
            blocked[key] = "static_prediction_requires_total_energy_eV_per_cell"
        elif contexts != {(target["unit"], target["source"], row["settings_hash"])}:
            blocked[key] = "static_training_unit_reference_or_method_mismatch"
        elif row["xml_sha256"] in known or counts[row["xml_sha256"]] > 1:
            blocked[key] = "static_label_duplicate_xml"
        else:
            score = predictions[key]
            compared[key] = dict(
                candidate_row_sha256=score.candidate_row_sha256, prediction=score.prediction,
                observed=row["total_ev"], prediction_minus_observed=score.prediction - row["total_ev"],
            )
    report["comparison"] = dict(
        dataset_sha256=dataset.content_hash, unit=target["unit"], compared=compared, blocked=blocked,
        independent_validation=False, scope="Selected diagnostics only; frozen training context is declared.",
    )
    report.pop("report_sha256")
    return dict(report, report_sha256=digest(report))


def _poscar_preview(
    project: Path, plan: JsonDict, workdir: str, settings: JsonDict, origin: Literal["mixed_csv", "stream", "ranking"],
    prior_geometries: dict[str, str] | None = None, *, ranking_context: JsonDict | None = None,
) -> JsonDict:
    from servers.ml_reopen import _structure_reader

    root = _workdir(project, workdir)
    read = _structure_reader(project)
    items, blocked = {}, {}
    geometry_owners = prior_geometries if prior_geometries is not None else {}
    check_static = (origin == "stream" and settings["task_family"] == "static"
                    and all(settings["periodic_boundary_flags"]) and not settings.get("incar_overrides"))
    for choice in plan["selected"]:
        key = choice["sample_id"]
        try:
            if not choice.get("poscar_path") or not choice.get("structure_sha256"):
                raise _SelectionIssue(f"{origin}_poscar_path_and_structure_sha256_required")
            relative = Path(choice["poscar_path"])
            if relative.is_absolute() or ".." in relative.parts or relative.name.upper().startswith("POTCAR"):
                raise _SelectionIssue("invalid_local_attachment")
            path = root / relative
            sha = choice["structure_sha256"]
            structure = read(str(path), sha)
            symbols = [symbol for symbol, n in zip(structure["symbols"], structure["counts"], strict=True)
                       for _ in range(n)]
            if choice.get("element") and choice["element"] not in symbols:
                raise _SelectionIssue("selected_element_not_in_poscar")
            # Stream identities are byte hashes. A changed title or wrapped coordinates
            # do not buy a second independent structure in the same static shortlist.
            geometry = None
            if check_static and not structure["selective_dynamics"]:
                geometry = digest([structure["structure_fingerprint"], structure["lattice_angstrom"], symbols])
                if geometry in geometry_owners:
                    raise _SelectionIssue("duplicate_static_geometry_review:" + geometry_owners[geometry])
            items[key] = dict(
                selection=choice, structure_sha256=sha, atom_order_sha256=digest(symbols),
                atom_count=len(symbols), selective_dynamics=structure["selective_dynamics"],
                structure_fingerprint=structure["structure_fingerprint"], descriptor_task_verified=False,
                **_preview_calls(project, path, key, sha, plan["plan_sha256"], settings),
            )
            if geometry is not None:
                geometry_owners[geometry] = key
        except _SelectionIssue as exc:
            blocked[key] = str(exc)
        except (AuthorizationTicketRootPolicyError, OSError):
            blocked[key] = "structure_path_unavailable"
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            blocked[key] = ("structure_digest_mismatch" if str(exc) == "candidate_poscar_digest_mismatch"
                            else f"invalid_{origin}_structure")
    result = dict(
        plan_sha256=plan["plan_sha256"], pool_sha256=plan["pool_sha256"],
        **({"model_sha256": plan["model_sha256"]} if origin == "stream" else {"artifact_sha256": plan["artifact_sha256"]}),
        **({"previous_handoff_sha256": plan["previous_handoff_sha256"]} if "previous_handoff_sha256" in plan else {}),
        **({"ranking_context": ranking_context} if ranking_context else {}),
        items=items, blocked=blocked, submission_requested=False, preview_only=True, source_xml_reread=False,
        scope="Pinned POSCAR bytes only; correspondence to descriptors and label method not independently verified.",
    )
    return dict(result, handoff_sha256=digest(result))


def selected_structures(
    project: Path, raw: JsonDict, plan: JsonDict, options: SelectionStructures,
) -> JsonDict:
    """Separate failed bindings without replacing selected samples or silently editing the plan."""
    plan_sha = plan["plan_sha256"]
    if options.expected_plan_sha256 and options.expected_plan_sha256 != plan_sha:
        raise ValueError("selected_structure_plan_mismatch")
    settings = options.model_dump(
        exclude={"workdir", "samples", "expected_plan_sha256", "additional_sources", "emt_feedback"}, exclude_unset=True,
    )
    if options.samples == "mixed_csv":
        return _mixed_preview(project, plan, options, settings)
    matrices = raw.get("feature_matrices") or [raw.get("feature_matrix")]
    datasets = raw.get("datasets") or [raw.get("dataset")] * len(matrices)
    sources = {
        src["id"]: (src, data)
        for matrix, data in zip(matrices, datasets, strict=True) if data
        for src in matrix["provenance"]
    }
    batches = [SelectionSource(workdir=options.workdir, samples=options.samples), *options.additional_sources]
    saved = any(isinstance(b.samples, DosRequestRef) for b in batches)
    if saved and not options.expected_plan_sha256:
        raise ValueError("saved_dos_request_requires_expected_plan_sha256")
    verify_xml = saved or len(matrices) > 1 or bool(options.additional_sources)
    roots = {} if verify_xml else {options.workdir: _workdir(project, options.workdir)}
    by_id: dict[str, list[tuple[str, JsonDict]]] = {}
    pins = {}
    remaining = 32 * 1024 * 1024
    selected_ids = {choice["sample_id"] for choice in plan["selected"]}
    for batch in batches:
        origin = None
        if isinstance(batch.samples, DosRequestRef):
            samples, pin, used = _saved_samples(project, batch.workdir, batch.samples, remaining)
            remaining -= used
            origin = dict(samples=pin, request_digest_checked=batch.samples.expected_file_sha256 is not None)
        else:
            samples = batch.samples
        for sample in samples:
            if isinstance(sample.get("id"), str) and sample["id"] in selected_ids:
                by_id.setdefault(sample["id"], []).append((batch.workdir, sample))
                if origin:
                    pins[sample["id"]] = origin
    items, blocked = {}, {}
    reread = False
    for choice in plan["selected"]:
        key = choice["sample_id"]
        if len(by_id.get(key, [])) != 1 or key not in sources:
            blocked[key] = "unique_dos_sample_and_dataset_required"
            continue
        source, dataset = sources[key]
        try:
            directory, sample = by_id[key][0]
            if directory not in roots:
                roots[directory] = _workdir(project, directory)
            root = roots[directory]
            item = _prepare(project, root, sample, source, dataset, choice, plan_sha, settings)
            if verify_xml:
                observed = _xml_digest(project, root, source)
                reread = True
                if observed != choice["source_sha256"].lower():
                    raise _SelectionIssue("descriptor_xml_digest_mismatch")
                item["descriptor_origin"] = dict(
                    workdir=directory, xml_path=source["path"], xml_sha256=observed,
                    structure_path=sample["evidence"]["structure"]["path"],
                )
                if key in pins:
                    item["descriptor_origin"].update(pins[key])
            items[key] = item
        except _SelectionIssue as exc:
            blocked[key] = str(exc)
        except (AuthorizationTicketRootPolicyError, OSError):
            blocked[key] = "structure_path_unavailable"
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
            blocked[key] = "verify_descriptor_task_structure_hash_and_atom_order"
    result = dict(
        plan_sha256=plan_sha, pool_sha256=plan["pool_sha256"], cost_unit=plan["cost_unit"],
        items=items, blocked=blocked, submission_requested=False, preview_only=True, source_xml_reread=reread,
    )
    return dict(result, handoff_sha256=digest(result))
