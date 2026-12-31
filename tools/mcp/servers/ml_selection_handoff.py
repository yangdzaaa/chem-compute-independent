"""Bind a fresh ML selection to read-only canonical and VASP preview inputs."""

from pathlib import Path
from typing import Annotated, Literal

from chem_compute_core.engine_worker import worker_local_directory
from chem_compute_core.runtime_support import JsonDict
from chem_compute_ml.matrix_regression import digest
from pydantic import BaseModel, ConfigDict, Field

from servers.authorization import AuthorizationTicketRootPolicyError, assert_no_reparse_path
from servers.ml_data import _check_dataset_paths


class SelectionStructures(BaseModel):
    """Reuse the original DOS samples and give explicit settings for a preview only."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_min_length=1)
    workdir: str
    samples: list[JsonDict] = Field(
        min_length=1,
        description="Copy dos_batch.samples, including id, task_id, source_sha256, path and evidence.structure.path.",
    )
    task_family: Literal["static", "relax"]
    periodic_boundary_flags: list[bool] = Field(min_length=3, max_length=3)
    kpoints: list[Annotated[int, Field(ge=1)]] = Field(min_length=3, max_length=3)
    incar_overrides: dict[str, str | int | float | bool] = Field(default_factory=dict)
    parameter_reasons: dict[str, str] = Field(default_factory=dict)
    expected_plan_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")


class _SelectionIssue(ValueError):
    """A failed binding with a stable, path-free message."""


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
        selection=choice, structure_sha256=sha, atom_order_sha256=digest(symbols),
        atom_count=len(symbols), selective_dynamics=structure["selective_dynamics"],
        site_atoms=resolved, metadata=metadata, descriptor_method=source["method"],
        resolved_sites=source["resolved_sites"],
        descriptor_task_verified=(
            checks.get("task_identity_verified") is True and source.get("task_id_verified") is True
        ),
        canonical_call=dict(server="structure", tool="structure_prepare_canonical_package", arguments=canonical),
        preview_call=dict(server="vasp", tool="vasp_input_bundle_compile", arguments=preview),
    )


def selected_structures(
    project: Path, raw: JsonDict, plan: JsonDict, options: SelectionStructures,
) -> JsonDict:
    """Separate failed bindings without replacing selected samples or silently editing the plan."""
    plan_sha = plan["plan_sha256"]
    if options.expected_plan_sha256 and options.expected_plan_sha256 != plan_sha:
        raise ValueError("selected_structure_plan_mismatch")
    root = Path(options.workdir)
    if not root.is_relative_to(project) or ".." in root.parts:
        raise ValueError("invalid_descriptor_workdir")
    root = worker_local_directory(root, project_root=project)
    settings = options.model_dump(exclude={"workdir", "samples", "expected_plan_sha256"}, exclude_unset=True)
    matrices = raw.get("feature_matrices") or [raw.get("feature_matrix")]
    datasets = raw.get("datasets") or [raw.get("dataset")] * len(matrices)
    sources = {
        src["id"]: (src, data)
        for matrix, data in zip(matrices, datasets, strict=True) if data
        for src in matrix["provenance"]
    }
    by_id: dict[str, list[JsonDict]] = {}
    for sample in options.samples:
        if isinstance(sample.get("id"), str):
            by_id.setdefault(sample["id"], []).append(sample)
    items, blocked = {}, {}
    for choice in plan["selected"]:
        key = choice["sample_id"]
        if len(by_id.get(key, [])) != 1 or key not in sources:
            blocked[key] = "unique_dos_sample_and_dataset_required"
            continue
        source, dataset = sources[key]
        try:
            items[key] = _prepare(project, root, by_id[key][0], source, dataset, choice, plan_sha, settings)
        except _SelectionIssue as exc:
            blocked[key] = str(exc)
        except (AuthorizationTicketRootPolicyError, OSError):
            blocked[key] = "structure_path_unavailable"
        except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
            blocked[key] = "verify_descriptor_task_structure_hash_and_atom_order"
    result = dict(
        plan_sha256=plan_sha, pool_sha256=plan["pool_sha256"], cost_unit=plan["cost_unit"],
        items=items, blocked=blocked, submission_requested=False, preview_only=True, source_xml_reread=False,
    )
    return dict(result, handoff_sha256=digest(result))
