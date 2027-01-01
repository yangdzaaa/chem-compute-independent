"""Shared advanced analysis/scene operations for GUI, MCP and desktop hosts."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from chem_compute_core.molecular_operations import OPERATIONS as OPERATIONS
from chem_compute_core.molecular_scene import MolecularScene, render_animation, render_scene
from chem_compute_core.scientific_plot import ScientificPlot

from chem_compute_core import molecular_analysis as molecular
from chem_compute_core import multiwfn_backend, scalar_analysis
from chem_compute_ops.project_file_store import ProjectFileError, ProjectFileStore
from chem_compute_ops.project_plots import (
    ProjectPlotService,
    plot_from_profile,
    save_binary,
)


class _ImportHint(NamedTuple):
    stamp: tuple[int, ...]
    default_key: str
    key: str
    requested: int | None
    final_index: int | None


class ProjectAnalysisService:
    def __init__(self, files: ProjectFileStore, *, readers=None, field_registry=None, read_task=None):
        self.files, self.readers, self.field_registry = files, readers or {}, field_registry
        self.read_task = read_task
        import threading

        self._cancelled = threading.Event()
        # One small hint, never file contents or mutable analysis arrays.
        self._last_import: _ImportHint | None = None

    def cancel(self):
        self._cancelled.set()
        return {"status": "cancellation_requested"}

    def conformer_inputs(self, request, writers):
        from chem_compute_core.stage_response import build_stage_response

        # Count only acknowledged saves, including any before a later I/O failure.
        # These are input decks, not evidence of a running or completed engine.
        receipts: list[dict[str, Any]] = []
        try:
            response = self._conformer_inputs(request, writers, receipts)
        except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
            response = {"status": "blocked", "blockers": [str(exc)],
                        "error_code": getattr(exc, "code", type(exc).__name__)}
        result = response.get("result", response)
        written = any(item.get("reused") is False for item in receipts)
        preview = result.get("review_only") is True and result["status"] != "blocked"
        if result["status"] == "blocked":
            stage = "blocked"
        elif written:
            stage = "inputs_written"
        elif receipts and all(item.get("reused") is True for item in receipts):
            stage = "inputs_reused"
        else:
            stage = "plan_created"
        response["stage_response"] = build_stage_response(
            source_mode="preview" if preview else "real.local", backend="local.file",
            stage=stage, files_written=written, input_hash=result.get("source_sha256"),
            blockers=result.get("blockers", []) + [
                row["reason"] for row in result.get("candidates", []) if row.get("status") == "blocked"
            ],
        )
        return response

    def _conformer_inputs(self, request, writers, receipts):
        from chem_compute_core.molecular_candidates import candidates, frozen_coordinates

        from .molecular_summaries import staged_followup_outputs

        params=request["parameters"]
        engine=request["engine"]
        if engine == "pyscf" and (params.get("review_only") is not True or params.keys() - {
            "review_only", "smiles", "charge", "multiplicity", "spin_multiplicity", "expected_sha256",
            "rmsd_angstrom", "symmetry_aware", "atom_maps", "degeneracies", "preview_scene",
            "skip_invalid_frames", "screening_energy_unit",
        }):
            raise ValueError("pyscf_starting_geometry_review_only")
        workload = "workload_review" in params
        if workload:
            # Resolve the pinned selection with coordinates for in-memory deck
            # comparison only. Never enter a writer or follow-up dispatch.
            if (params.get("review_only") is not True or "selection" not in params
                    or {"optimization_selection", "optimization_source", "single_point_selection",
                        "template_source", "checkpoint", "freeze_coordinates", "modredundant",
                        "preview_scene", "basis_block", "ecp_block"} & params.keys()):
                raise ValueError("workload_requires_review_only_selection_and_plain_optimization")
            params = dict(params, review_only=False)
        checkpoint = params.get("checkpoint", False)
        if "old_checkpoint" in params or ("checkpoint" in params and engine != "gaussian"):
            raise ValueError("candidate_requires_new_gaussian_checkpoint_only")
        if type(checkpoint) is not bool and not (isinstance(checkpoint, str) and checkpoint):
            raise ValueError("candidate_checkpoint_boolean_or_basename_required")
        freeze = "freeze_coordinates" in params or "modredundant" in params
        if "constraints" in params or (freeze and (
                params.get("review_only") or "optimization_selection" in params or "optimization_source" in params
                or ("modredundant" in params and (engine != "gaussian" or "freeze_coordinates" in params)))):
            raise ValueError("candidate_use_freeze_coordinates_on_input_only")
        if "preview_scene" in params and (params.get("review_only") is not True
                or "optimization_selection" in params or "optimization_source" in params):
            raise ValueError("candidate_scene_requires_review_only")
        if "single_point_selection" in params:
            from .molecular_summaries import selected_single_points

            with staged_followup_outputs(self, receipts=receipts) as save:
                return selected_single_points(self, request, save)
        if "optimization_selection" in params or "optimization_source" in params:
            from chem_compute_core.molecular_followup import followup_inputs

            from .molecular_summaries import selected_followups

            with staged_followup_outputs(self, receipts=receipts) as save:
                if "optimization_selection" in params:
                    return selected_followups(self, request, save)
                version, reader = self.readers[engine]
                return followup_inputs(request, self._source, version, reader, save)
        if "spin_multiplicity" in params:
            from chem_compute_core.project_structure_declarations import state_integer

            # Validate both labels before projecting settings onto a candidate;
            # only its canonical multiplicity reaches the engine writers.
            params = params.copy()
            spin = state_integer(params.pop("spin_multiplicity"), "multiplicity")
            if "multiplicity" in params and state_integer(params["multiplicity"], "multiplicity") != spin:
                raise ValueError("conflicting_spin_multiplicity")
            params.setdefault("multiplicity", spin)
        raw,digest=self._source(request["source_path"])
        if params.get("expected_sha256", digest) != digest:
            raise ValueError("candidate_source_revision_mismatch")
        sd = Path(request["source_path"]).suffix.lower() in {".mol", ".sdf"}
        metadata: dict[str, Any] = {}
        if params.get("review_only", False) is not False or "selection" in params or "screening_energy_unit" in params:
            from chem_compute_core.molecular_candidates import reviewed_candidates

            rows, metadata = reviewed_candidates(
                raw, digest, params, sd=sd, source_path=request["source_path"], pyscf_starts=engine == "pyscf"
            )
        else:
            rows = list(candidates(raw, params, sd=sd))
        if "geometry_only_mass_sha256" in params and params["geometry_only_mass_sha256"] != digest:
            raise ValueError("candidate_mass_source_revision_mismatch")
        labelled = [row["frame_index"] for row in rows if row.get("mass_record", {}).get("nondefault_source_indices")]
        if labelled:
            confirmed = params.get("geometry_only_mass_sha256") == digest
            metadata.update(nondefault_mass_frames=labelled, mass_transfer="geometry_only_not_atomic_masses",
                            geometry_only_confirmed=confirmed)
            if not confirmed and not metadata.get("review_only"):
                for row in rows:
                    row.pop("coordinates", None)
                return {"status": "ok", "result": {
                    **metadata, "engine": engine, "status": "blocked", "review_only": True, "source_sha256": digest,
                    "source_path": request["source_path"], "candidates": rows, "scientifically_qualified": False,
                    "blockers": ["candidate_explicit_masses_require_geometry_only_mass_sha256"],
                }}
        if engine == "pyscf":
            rejected = sum(row.get("status") == "blocked" for row in rows)
            status = "blocked" if rejected == len(rows) else "partial" if rejected else "complete"
            return {"status": "ok", "result": {
                **metadata, "engine": engine, "source_sha256": digest, "status": status,
                "source_path": request["source_path"], "candidates": rows, "scientifically_qualified": False,
            }}
        suffix={"gaussian":"gjf","orca":"inp"}[engine]
        writer = writers[engine]
        if workload:
            from .molecular_summaries import optimization_workload

            plan = optimization_workload(self, request, params, rows, writer, suffix)
            return {"status": "ok", "result": {
                **metadata, "review_only": True, "status": "complete", "workload": plan,
                "source_path": request["source_path"], "source_sha256": digest, "engine": engine,
                "scientifically_qualified": False,
            }}
        if "template_source" in params:
            allowed = {"template_source", "smiles", "charge", "multiplicity", "rmsd_angstrom",
                       "expected_sha256", "atom_maps", "degeneracies", "skip_invalid_frames",
                       "symmetry_aware", "review_only", "selection", "preview_scene", "screening_energy_unit",
                       "geometry_only_mass_sha256"}
            spec = params["template_source"]
            extensions = {"orca": {".inp"}, "gaussian": {".gjf", ".com"}}
            if (params.keys() - allowed or not isinstance(spec, dict)
                    or spec.keys() - {"path", "expected_sha256"} or not isinstance(spec.get("path"), str)
                    or Path(spec["path"]).suffix.lower() not in extensions[engine]):
                raise ValueError("one_candidate_template_without_setting_overrides_required")
            template, revision = self._source(spec["path"])
            if ("expected_sha256" in spec or not metadata.get("review_only")) and spec.get("expected_sha256") != revision:
                raise ValueError("candidate_template_revision_mismatch")
            writer, metadata["template_audit"] = writers[engine + "_template"](template, params)
            checkpoint = bool(metadata["template_audit"].get("template_checkpoint"))
            metadata["template_source"] = {"path": spec["path"], "expected_sha256": revision}
        rejected = 0
        occupied: set[str] = set()
        with staged_followup_outputs(self, purpose="conformer_input", receipts=receipts) as reserve:
            for row in rows:
                if row.get("status") == "blocked":
                    rejected += 1
                elif not metadata.get("review_only") and "duplicate_of" not in row:
                    if freeze:
                        row["frozen_coordinates"] = frozen_coordinates(row, params)
                    stem=request["output_stem"]+"-"+row["candidate_id"][:16]
                    if checkpoint:
                        name = Path(stem).name + ".chk" if checkpoint is True else checkpoint
                        if name.casefold() in occupied:
                            raise ValueError("candidate_checkpoint_name_conflict:" + name)
                        occupied.add(name.casefold())
                        row["checkpoint_output"] = name
                    text=writer(row,params)
                    if checkpoint:
                        # Check the proposed sibling without reading a large CHK.
                        # A different launch directory needs a separate check.
                        target = str(Path(stem).with_name(row["checkpoint_output"]))
                        try:
                            with self.files.open_binary(target):
                                raise ValueError("candidate_checkpoint_name_conflict:" + target)
                        except ProjectFileError as exc:
                            if exc.status_code != 404:
                                raise
                    row["artifact"]=reserve(stem+"."+suffix,text.encode())
                    del row["coordinates"]
        status = "blocked" if rejected == len(rows) else "partial" if rejected else "complete"
        return {"status":"ok","result":{**metadata,"engine":engine,"source_sha256":digest,"status":status,
                "source_path":request["source_path"],"candidates":rows,"scientifically_qualified":False}}

    def _load(self, path: str) -> dict[str, Any]:
        with self.files.open_binary(path) as stream:
            document: dict[str, Any] = json.loads(stream.read())
            return document

    def _archive_snapshot(self, request: dict[str, Any]) -> tuple[dict[str, Any], str]:
        options = request.get("parameters") or {}
        if "expected_sha256" in options and ("document" in request or not request.get("path")):
            raise ValueError("pinned_analysis_requires_single_saved_path")
        raw, digest = self._source(request["path"])
        if options.get("expected_sha256", digest) != digest:
            raise ValueError("analysis_archive_revision_mismatch")
        return json.loads(raw), digest

    def _save(self, path: str, document: dict[str, Any], base: str | None = None) -> dict[str, Any]:
        saved = self.files.save(path, {"format": "text", "type": "file",
            "content": json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n", "base_sha256": base})
        return {"status": "saved", "path": path, "sha256": saved["hash"],
            "analysis_id": document.get("analysis_id"), "schema_version": document.get("schema_version")}

    def _source(self, path: str) -> tuple[bytes, str]:
        with self.files.open_binary(path) as stream:
            before = os.fstat(stream.fileno())
            raw = stream.read()
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("source_changed_during_analysis_read")
        return raw, hashlib.sha256(raw).hexdigest()

    def _import_snapshot(
        self, path: str, index: int | None, hint: _ImportHint | None,
    ) -> tuple[bytes | None, str, tuple[int, ...]]:
        raw = None
        with self.files.open_binary(path) as stream:
            info = os.fstat(stream.fileno())
            stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            # Metadata only chooses the read strategy. Always hash the entire
            # current file, including jobs outside the selected segment.
            if (hint and hint.stamp == stamp and info.st_size >= (1 << 20)
                    and (index == hint.requested or (hint.final_index is not None and index in (None, hint.final_index)))):
                checksum = hashlib.sha256()
                while chunk := stream.read(128 * 1024):
                    checksum.update(chunk)
                digest = checksum.hexdigest()
            else:
                raw = stream.read()
                digest = hashlib.sha256(raw).hexdigest()
        return raw, digest, stamp

    def _import_document(
        self, request: dict[str, Any], *, snapshot: tuple[bytes, str] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        path, engine = request["source_path"], request["engine"]
        version, reader = self.readers[engine]
        options = request.get("parameters") or {}
        index = request.get("segment_index")
        read_options = {"segment_index": index} if index is not None else {}
        if "relaxed_scan" in options:
            if engine not in {"orca", "gaussian"} or options["relaxed_scan"] is not True or set(options) != {"relaxed_scan"}:
                raise ValueError(f"explicit_{engine}_relaxed_scan_import_required")
            read_options["relaxed_scan"] = True

        hint = self._last_import
        stamp = None
        if snapshot is None:
            raw, digest, stamp = self._import_snapshot(path, index, hint)
        else:
            # Only supplied internally, from the same operation's _source read.
            raw, digest = snapshot
        task = self._task_source(request, digest=digest)[0] if "task_id" in request else {}

        def cache_key(selector: int | None) -> str:
            binding = [digest, engine, version, path, selector, task]
            if "relaxed_scan" in read_options:
                binding.append(f"{engine}.relaxed_scan.v1")
            return molecular.identity(binding)

        key = cache_key(index)
        default_key = cache_key(None) if index is not None else key
        # The two selector spellings name the same final bytes. ORCA stores
        # the spelling in source.selection, which also changes analysis_id.
        if (hint and hint.default_key == default_key and hint.key != key and hint.final_index is not None
                and (index is None or (type(index) is int and index == hint.final_index))):
            previous, found = self._cached_projection("molecular-analysis", hint.key, None)
            if found:
                source = previous["source"]
                if engine == "orca":
                    source["selection"] = "last_job_only" if index is None else "explicit"
                    previous = molecular.result_document(previous["data"], engine=engine, source=source)
                return previous, True

        def parse() -> dict[str, Any]:
            payload = raw
            if payload is None:
                # Cache evicted or damaged: pin the actual parser input too.
                payload, revision = self._source(path)
                if digest != revision:
                    raise ValueError("source_changed_during_analysis_read")
            parsed = reader(path, payload, **read_options)
            source = parsed["source"]
            if source.get("sha256", digest) != digest or source.get("path", path) != path:
                raise ValueError("analysis_source_identity_mismatch")
            return molecular.result_document(parsed["data"], engine=engine,
                source={"path": path, "sha256": digest, "parser_version": version, **source, **task})

        document, reused = self._cached_projection("molecular-analysis", key, parse)
        if stamp is None:
            return document, reused
        source = document["source"]
        selected = source.get("segment_index")
        last = None
        if (version.startswith(engine + ".scientific-reader.") and type(selected) is int
                and source.get("segment_count") == selected + 1 and index in (None, selected)
                and ((engine == "gaussian" and source.get("policy") == "current_segment_only")
                     or (engine == "orca" and source.get("selection") in ("last_job_only", "explicit")))):
            last = selected
        self._last_import = _ImportHint(stamp, default_key, key, index, last)
        return document, reused

    def _task_source(self, request, *, digest=None):
        """Bind explicit task selections before numerical work or cache lookup."""
        task_id = request["task_id"]
        record = self.read_task(task_id) if task_id and self.read_task else None
        if not record:
            raise ValueError("analyzed_project_task_required")
        result = (record.get("operation_results") or {}).get("analyze") or {}
        parsed = result.get("analysis_result") or (result.get("result") or {}).get("parsed") or {}
        for key, expected in (("task_id", task_id), ("calculation_id", record.get("calculation_id"))):
            ids = {item.get(key) for item in (record, result, parsed) if item.get(key)}
            if expected:
                ids.add(expected)
            if len(ids) > 1:
                raise ValueError("task_analysis_identity_mismatch")
        engines = {v for v in ((record.get("context") or {}).get("engine"), parsed.get("engine"),
                               request.get("engine")) if v and v != "unknown"}
        if len(engines) > 1:
            raise ValueError("task_engine_mismatch")
        outputs = {}
        for manifest in (record.get("output_identity"), result.get("output_identity")):
            for name, item in (manifest or {}).items():
                if not isinstance(item, dict) or not item.get("sha256"):
                    continue
                if name in outputs and outputs[name] != item["sha256"]:
                    raise ValueError("task_output_identity_mismatch")
                outputs[name] = item["sha256"]
        if request["operation"] == "from_task":
            from .molecular_summaries import task_segment

            segment = task_segment(parsed)
            if request.get("segment_index", segment) != segment:
                raise ValueError("task_segment_mismatch")
            digest = parsed.get("source_sha256")
            if digest and outputs and digest not in outputs.values():
                raise ValueError("task_output_identity_mismatch")
        elif not digest or digest not in outputs.values():
            raise ValueError("task_output_identity_mismatch")
        binding = {"task_id": task_id, "engine": next(iter(engines), None),
                   "task_analysis_id": record.get("analysis_id"), "calculation_id": record.get("calculation_id")}
        return binding, record, result, parsed

    @staticmethod
    def _check_cube_header(stream):
        # A masked surface is meaningful only together with its valid nodes.
        if any(b"restricted-domain" in stream.readline(4096).lower() for _ in range(2)):
            raise ValueError("restricted_cube_requires_surface_pair_and_domain")

    def _check_cube_domain(self, path, digest):
        """Native RDG/IRI files retain the original two Multiwfn comments.

        Their domain is stored separately. The native publisher prefixes each
        artifact independently, so match the sibling by name AND Cube digest.
        """
        cube = Path(path)
        suffixes = (".domain.json", ".sciyue-domain.json")
        names = {cube.name + suffix for suffix in suffixes}
        prefix = re.compile(r"^(?:[a-f0-9]{64}-)?[a-f0-9]{12}_")
        if prefix.match(cube.name):
            base = prefix.sub("", cube.name)
            aliases = {base + suffix for suffix in suffixes}
            directory = str(cube.parent) if cube.parent != Path(".") else ""
            names.update(row["name"] for row in self.files.list(directory) if prefix.sub("", row["name"]) in aliases)
        for name in sorted(names):
            try:
                record = self.files.get(str(cube.with_name(name)), type="file", format="text")
            except ProjectFileError as exc:
                if exc.status_code == 404:
                    continue
                raise
            sidecar = json.loads(record["content"])
            if (not isinstance(sidecar, dict) or sidecar.get("schema") != "sciyue-surface-domain/v1"
                    or sidecar.get("sourceRevision") != digest):
                raise ValueError("cube_domain_identity_mismatch")
            domain = sidecar.get("validDomain")
            if not isinstance(domain, dict) or domain.get("kind") != "full-grid" or domain.keys() & {"mask", "maskBinary", "maskBase64"}:
                raise ValueError("restricted_cube_requires_bound_domain")

    def _grid(self, request):
        if request.get("grid") is not None:
            if request.get("field_path") or "task_id" in request:
                raise ValueError("field_source_requires_one_verified_file_or_inline_grid")
            grid = dict(request["grid"])
        else:
            path = request["field_path"]
            cube = Path(path).suffix.lower() in {".cub", ".cube"}
            with self.files.open_binary(path) as stream:
                if cube:
                    self._check_cube_header(stream)
                    stream.seek(0)
                grid = self.field_registry.read_field(path, stream,
                    component=request.get("component"), max_points=request.get("max_points", 2_000_000))
            if cube:
                self._check_cube_domain(path, grid["source_sha256"])
            if "task_id" in request:
                grid["project_task"] = self._task_source(request, digest=grid["source_sha256"])[0]
        if "validDomain" in grid and (grid["validDomain"] or {}).get("kind") != "full-grid":
            raise ValueError("restricted_cube_requires_surface_pair_and_domain")
        if "scalar_unit" in request:
            unit = request["scalar_unit"].strip()
            if unit.lower() in {"", "unknown", "not provided"}:
                raise ValueError("explicit_scalar_unit_required")
            existing = (grid.get("unit") or "").strip()
            if existing.lower() in {"", "unknown", "not provided"}:
                grid.update(unit=unit, unit_declaration="explicit user analysis parameter", unit_status="declared")
            elif unit != existing:
                raise ValueError("scalar_unit_conflicts_with_grid_conversion_required")
        return grid

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        operation = request["operation"]
        if request.get("plot_path") and request["plot_path"] == request.get("output_path"):
            raise ValueError("plot_and_analysis_require_distinct_paths")
        if operation == "cancel":
            return self.cancel()
        if operation == "capabilities":
            import inspect

            from chem_compute_core.molecular_fragments import Components

            functions = {"tables": molecular.tables, "uv_vis": molecular.spectrum, "raman": molecular.spectrum,
                "vibration": molecular.vibration_frames, "trajectory": molecular.trajectory,
                "profile": scalar_analysis.profile, "slice": scalar_analysis.slice_grid,
                "integrate": scalar_analysis.integrate, "combine": scalar_analysis.combine,
                "isosurface": scalar_analysis.isosurface}
            return {"status": "ok", "schema_version": molecular.VERSION, "operations": OPERATIONS,
                "engines": sorted(self.readers), "multiwfn": multiwfn_backend.capabilities(),
                "parameter_signatures": {name: str(inspect.signature(function)) for name, function in functions.items()},
                "scene_schema": MolecularScene.model_json_schema(),
                "fragment_energies_schema": Components.model_json_schema(),
                "source_index_base": 0, "frontend_framework_required": False}
        if operation=="spectra_batch":
            from functools import partial

            from chem_compute_core.molecular_spectra import attach_absorbance, batch

            from chem_compute_ops.molecular_summaries import _summary_task_source

            parameters = request["parameters"]
            cache_projections = parameters.get("cache_projections", False)
            if type(cache_projections) is not bool:
                raise ValueError("cache_projections_must_be_boolean")
            use_cache = parameters.get("weighted") or "ensemble" in parameters or cache_projections
            cache = self._spectral_projection if use_cache else None
            # A compact reply and a full editable plot can share a single parse.
            plot_path = request.get("plot_path")
            compact_plot = (plot_path or "experimental_trace" in parameters) and parameters.get("detail") == "compact"
            if compact_plot:
                parameters = {**parameters, "detail": "full"}
            result = batch(
                parameters, self._source, self.readers, cached_projection=cache,
                resolve_task=partial(_summary_task_source, self),
            )
            if "experimental_trace" in parameters:
                attach_absorbance(result, parameters["experimental_trace"], self._source)
            if plot_path:
                try:
                    from chem_compute_ops.molecular_plots import batch_plot

                    default = "weighted" if result["weighted"] else "sources"
                    plot = batch_plot(result, parameters.get("plot_series", default))
                except ValueError as exc:
                    result["plot"] = {"status": "blocked", "reason": str(exc)}
                else:
                    result["plot"] = self._save_plot(request, plot)
            if compact_plot:
                result["detail"] = "compact"
                for row in result["rows"]:
                    row.pop("points", None)
            return self._finish(request, result)
        if operation == "output_summaries":
            from chem_compute_ops.molecular_summaries import (
                ensemble_templates,
                frequency_upgrade_template,
                representative_selections,
                single_point_selection,
                summaries,
            )

            summary = summaries(self, request)
            receipt = self._finish(request, summary)
            if receipt["status"] == "saved":
                receipt["source_counts"] = summary["source_counts"]
                if "imaginary_review_counts" in summary:
                    receipt["imaginary_review_counts"] = summary["imaginary_review_counts"]
                if "optimization_counts" in summary:
                    receipt["optimization_counts"] = summary["optimization_counts"]
                if "followup_review" in summary:
                    links = summary["followup_review"]
                    receipt["followup_status"] = links["status"]
                    if links["status"] == "linked":
                        templates = ensemble_templates(links, receipt)
                        if templates:
                            receipt["ensemble_templates"] = templates
                        if "single_point_model" not in links:
                            receipt["single_point_template"] = frequency_upgrade_template(receipt["path"], receipt["sha256"])
                    else:
                        receipt["followup_reason"] = links["reason"]
                        if links["status"] == "partial":
                            receipt["single_point_selection"] = single_point_selection(links, receipt["sha256"])
                if "geometry_review" in summary:
                    receipt["representative_selections"] = representative_selections(summary, receipt["sha256"])
            return receipt
        if operation == "reaction_free_energies":
            from functools import partial

            from chem_compute_ops.molecular_plots import ensemble_plot, reaction_plot
            from chem_compute_ops.molecular_summaries import _summary_task_source

            resolve_task = partial(_summary_task_source, self)

            parameters = dict(request["parameters"])
            selection = parameters.pop("plot_reaction", None)
            populations = parameters.pop("plot_ensemble", None)
            if "cases" in parameters:
                from chem_compute_core.molecular_cycles import evaluate

                result = evaluate(
                    parameters, self._source, self.readers, cached_parse=self._thermal_projection,
                    resolve_task=resolve_task,
                )
            else:
                from chem_compute_core.molecular_reactions import reaction_batch

                engine = request["engine"]
                version, reader = self.readers[engine]
                result = reaction_batch(engine, version, parameters, self._source, reader, resolve_task=resolve_task)
            if request.get("plot_path"):
                try:
                    if populations is not None and selection is not None:
                        raise ValueError("select_one_of_plot_ensemble_or_plot_reaction")
                    if (isinstance(populations, dict) and "compare" in populations
                            and populations.get("quantity") == "relative_g_kj_mol"):
                        from chem_compute_core.molecular_cycles import archived_populations

                        result = archived_populations(result, populations)
                    plot = ensemble_plot(result, populations) if populations is not None else reaction_plot(result, selection)
                except ValueError as exc:
                    result["plot"] = {"status": "blocked", "reason": str(exc)}
                else:
                    result["plot"] = self._save_plot(request, plot)
            if request.get("output_path"):
                from chem_compute_ops.molecular_summaries import ensemble_actions

                saved_metrics = {"reused_sources": result.pop("reused_sources")} if "cases" in parameters else {}
                stored = {**self._finish(request, result), **saved_metrics}
                actions = ensemble_actions(result, stored["path"], stored["sha256"])
                if actions:
                    stored["ensemble_actions"] = actions
                return stored
            return self._finish(request, result)
        if operation == "fragment_energies":
            from chem_compute_core.molecular_fragments import analyze_fragments

            engine = request["engine"]
            version, reader = self.readers[engine]
            evidence = None
            if request.get("source_path"):
                path = request["source_path"]
                raw, digest = self._source(path)
                evidence = reader(path, raw, segment_index=request.get("segment_index"), fragment_energy=True)
                evidence.update(path=path, sha256=digest, reader=version)
            return self._finish(request, analyze_fragments(engine,request["parameters"],evidence))
        if operation == "irc_endpoints":
            from .molecular_irc_jobs import check_irc_request, review_bidirectional

            engine = request["engine"]
            version, reader = self.readers[engine]

            parameters = request.get("parameters") or {}
            if "review_bidirectional" in parameters:
                return self._finish(request, review_bidirectional(self, request, reader))
            if "prepare" in parameters:
                from chem_compute_ops.molecular_irc_jobs import prepare_irc_jobs

                return prepare_irc_jobs(self, request)

            snapshots: dict[str, tuple[bytes, str]] = {}

            def snapshot(path: str) -> tuple[bytes, str]:
                if path not in snapshots:
                    snapshots[path] = self._source(path)
                return snapshots[path]

            def read(spec: dict[str, Any], role: str) -> dict[str, Any]:
                if role in {"reactant", "product"} and "optimization" in spec:
                    from .molecular_irc_jobs import _frequency_pair, _handoff_record

                    if not parameters.get("electronic_model"):
                        raise ValueError("split_endpoint_electronic_model_required")
                    frequency, source, _ = _frequency_pair(
                        self, engine, version, reader, snapshot, spec,
                        {"phase": "review", "irc": parameters, "electronic_model": parameters["electronic_model"],
                         "spin_tolerance": parameters.get("spin_tolerance")},
                        spec["optimization"], spec["atom_map"],
                    )
                    return _handoff_record(source, frequency)
                raw, digest = snapshot(spec["path"])
                extra = {"irc_source": snapshot} if engine == "orca" and role in {"forward", "reverse"} else {}
                record = reader(spec["path"], raw, segment_index=spec.get("segment_index"), irc_role=role, **extra)
                if engine == "gaussian" and record.get("path_direction") and record["segment"]["segment_count"] > 1:
                    if spec.get("segment_index") is None:
                        raise ValueError("bidirectional_irc_segment_index_required")
                    other = parameters["sources"]["reverse" if role == "forward" else "forward"]
                    if (Path(other["path"]) == Path(spec["path"]) and other.get("segment_index") is not None
                            and other["segment_index"] != spec["segment_index"]):
                        raise ValueError("bidirectional_irc_segment_mismatch")
                return {**record, "path": spec["path"], "sha256": digest, "reader": version}

            result = check_irc_request(request, parameters, read)
            if request.get("plot_path"):
                from .molecular_plots import save_irc_plot

                result["plot"] = save_irc_plot(self, request, engine, result)
            return self._finish(request, {**result, "engine": engine})
        if operation == "from_task":
            from .molecular_summaries import import_task_arrays, registered_log, task_segment

            task, record, result, parsed = self._task_source(request)
            cclib = parsed.get("cclib") or {}
            data = dict(cclib.get("data", cclib))
            family = parsed.get("family_evidence") or {}
            if family.get("counterpoise_detected") or "oniom_gridpoints" in family or parsed.get("energy_scope")=="qmmm":
                data = {**data, "energy_scope":"fragment_or_layer"}
            if parsed.get("printed_electronic"):
                data = {**data, "printed_electronic": parsed["printed_electronic"]}
            if not data.get("atomcoords"):
                document = import_task_arrays(self, request, task, record, result, parsed)
            else:
                # Archived arrays need no file unless the caller also chose
                # a specific source. In that case verify the same revision.
                if "source_path" in request:
                    registered_log(self, request, task, record, result, verify_bytes=True)
                document = molecular.result_document(data, engine=task["engine"] or "unknown",
                    source={"task_id": request["task_id"], "task_analysis_id": record.get("analysis_id"),
                        "segment_index": task_segment(parsed),
                        "calculation_id": record.get("calculation_id"),
                        "input_identity": result.get("input_identity") or record.get("input_identity"),
                        "analysis_input_identity": result.get("analysis_input_identity") or record.get("analysis_input_identity"),
                        "output_identity": result.get("output_identity") or record.get("output_identity"),
                        "parser_contract": result.get("parser_contract"), "sha256": parsed.get("source_sha256")})
            return self._finish(request, document)
        if operation == "import":
            document, reused = self._import_document(request)
            if request.get("output_path"):
                return {**self._save(request["output_path"], document, request.get("base_sha256")), "parser_reused": reused}
            return {"status": "ok", "document": document, "parser_reused": reused}
        if operation == "load":
            document, digest = self._archive_snapshot(request)
            loaded: dict[str, Any] = {"status": "ok", "document": document, "sha256": digest}
            if isinstance(document, dict) and document.get("schema_version") == "molecular.summary.v1":
                from chem_compute_ops.molecular_summaries import (
                    ensemble_templates,
                    frequency_upgrade_template,
                    representative_selections,
                    single_point_selection,
                )

                if "geometry_review" in document:
                    loaded["representative_selections"] = representative_selections(document, digest)
                links = document.get("followup_review")
                if isinstance(links, dict) and links.get("status") == "partial":
                    loaded["single_point_selection"] = single_point_selection(links, digest)
                if isinstance(links, dict) and links.get("status") == "linked":
                    templates = ensemble_templates(links, {"path": request["path"], "sha256": digest})
                    if templates:
                        loaded["ensemble_templates"] = templates
                        if "single_point_model" not in links:
                            loaded["single_point_template"] = frequency_upgrade_template(request["path"], digest)
            if isinstance(document, dict) and document.get("schema_version") in (
                    "molecular.reaction.v1", "molecular.cycles.v1"):
                from chem_compute_ops.molecular_summaries import ensemble_actions

                actions = ensemble_actions(document, request["path"], digest)
                if actions:
                    loaded["ensemble_actions"] = actions
            if (isinstance(document, dict) and document.get("schema_version") == "molecular.spectra.v1"
                    and isinstance(document.get("rows"), list)):
                from chem_compute_core.molecular_spectra import vibrational_archive

                vibrations = vibrational_archive(document)
                if vibrations or (document["rows"] and all(isinstance(row, dict) and row.get("kind") == "nmr"
                                            and row.get("status") == "available" for row in document["rows"])):
                    groups = document.get("weighted")
                    use_groups = groups and all(isinstance(g, dict) and g.get("status") == "available" for g in groups)
                    loaded["vibration_export_template" if vibrations else "nmr_export_template"] = {
                        "operation": "export_data", "format": "xlsx", "path": request["path"],
                        "parameters": {"expected_sha256": digest, "plot_series": "weighted" if use_groups else "sources"},
                    }
                cases = [row["case"] for row in document["rows"] if isinstance(row, dict)
                         and row.get("kind") == "uv_vis" and row.get("status") == "available"
                         and type(row.get("case")) is int and row["case"] >= 0 and row.get("sticks") and not row.get("omitted")]
                if cases and len(set(cases)) == len(cases):
                    loaded["uv_template"] = {"operation": "uv_vis", "path": request["path"],
                                             "parameters": {"expected_sha256": digest, "cases": cases}}
                    if (isinstance(document.get("experimental_trace"), dict)
                            and document["experimental_trace"].get("status") == "available"):
                        loaded["uv_template"]["parameters"].update(
                            normalize=True, experimental_trace={"from_archive": True},
                        )
            if (isinstance(document, dict) and document.get("schema_version") == "chem.compute.molecular-scene.v1"
                    and molecular.saved_mode_source(document)):
                loaded["mode_view"] = dict(operation="scene", path=request["path"],
                                           parameters=dict(expected_sha256=digest, frame_index=document.get("frame_index", 0)))
            return loaded
        if operation == "save":
            document = request["document"]
            if document.get("schema_version") == "chem.compute.molecular-scene.v1":
                document = MolecularScene.model_validate(document).model_dump(mode="json")
            elif document.get("schema_version") == molecular.VERSION:
                document = molecular.result_document(document["data"], engine=document["engine"], source=document["source"])
            return self._save(request["path"], document, request.get("base_sha256"))
        if operation == "revisions":
            return {"status": "ok", "revisions": self.files.list_revisions(request["path"])}
        if operation == "restore":
            return {"status": "restored", **self.files.restore_revision(request["path"], request["revision_id"], base_sha256=request["base_sha256"])}
        if operation in {"field", "profile", "slice", "integrate", "isosurface", "combine"}:
            grid = self._grid(request)
            parameters = request.get("parameters") or {}
            if operation == "field":
                result = grid
            elif operation == "combine":
                result = scalar_analysis.combine([grid, *[self._grid(item) for item in request["other_fields"]]], **parameters)
            elif operation == "isosurface":
                result = scalar_analysis.isosurface(grid, mapping=self._grid(request["mapping"]) if request.get("mapping") else None, **parameters)
            else:
                result = getattr(scalar_analysis, {"slice": "slice_grid"}.get(operation, operation))(grid, **parameters)
            if grid.get("project_task") and not request.get("grid"):
                result["project_task"] = grid["project_task"]
            if operation == "profile" and request.get("plot_path"):
                if any(p["y"] is not None for p in result["points"]):
                    plot = plot_from_profile(result, grid)
                    # A Gaussian Cube reader also serves ORCA and xTB fields.
                    source = plot.datasets[0].source
                    if grid.get("format") == "gaussian_cube":
                        source.engine = request.get("engine")
                    if "task_id" in request:
                        task = grid["project_task"]
                        source.task_id, source.task_analysis_id = task["task_id"], task["task_analysis_id"]
                        source.calculation_id, source.engine = task["calculation_id"], task["engine"]
                    result["plot"] = self._save_plot(request, plot)
                else:
                    result["plot"] = {"status": "blocked", "reason": "profile_outside_field"}
            return self._finish(request, result)
        if operation == "convert_wavefunction":
            return self._convert_wavefunction(request)
        if operation=="multiwfn" and request.get("family")=="crosscheck":
            from chem_compute_ops.molecular_native_batch import batch

            if "task_id" in request:
                raise ValueError("crosscheck_requires_individual_sources_without_shared_task_id")
            return self._finish(request,batch(self,request))
        if operation in {"wavefunction", "multiwfn"}:
            return self._wavefunction(request)
        if operation == "vibration" and request.get("source_path"):
            parameters = dict(request.get("parameters") or {})
            binding = parameters.get("mode_binding")
            if not isinstance(binding, dict) or any(k in request for k in ("path", "document", "task_id")):
                raise ValueError("vibration_requires_one_bound_mode_source")
            try:
                if "summary_task" in binding:
                    from chem_compute_ops.molecular_summaries import _summary_task_source

                    _summary_task_source(self, {
                        **binding["summary_task"], "engine": request["engine"], "path": binding["thermal_path"],
                        "expected_sha256": binding["witnesses"][binding["thermal_path"]],
                        "segment_index": binding["thermal_segment_index"],
                    })
                for filename, digest in binding["witnesses"].items():
                    if filename != request["source_path"] and self._source(filename)[1] != digest:
                        raise ValueError("vibration_witness_revision_mismatch")
                imported = self.execute(dict(operation="import", engine=request["engine"],
                                             source_path=request["source_path"], segment_index=request["segment_index"]))
                mapped = molecular.checked_mode_document(imported["document"], parameters)
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, ProjectFileError) as exc:
                return {"status": "blocked", "reason": str(exc)}
            parameters.pop("mode_binding")
            animation = molecular.vibration_frames(mapped, **parameters)
            if binding.get("observation") == "printed_negative_mode":
                animation["interpretation"] = "normal_mode_visualization_not_trajectory_or_ts_assignment"
                count = len(animation["frames"])
                if count % 4 == 0 and animation["amplitude_angstrom"] > 0:
                    animation["extrema_indices"] = [count // 4, 3 * count // 4]
            scene = MolecularScene(
                scene_id=mapped["analysis_id"] + ".mode." + str(parameters["mode_index"]),
                atomnos=animation["atomnos"], frames=animation["frames"],
                source={**animation, "mode_binding": binding, "frames": None},
            )
            return self._finish(request, scene.model_dump(mode="json"))
        if operation == "uv_vis" and "cases" in (request.get("parameters") or {}):
            from chem_compute_core.molecular_spectra import archived_uv, attach_absorbance

            from chem_compute_ops.molecular_plots import batch_plot

            if "document" in request or not request.get("path") or any(
                request.get(key) and Path(request[key]) == Path(request["path"]) for key in ("output_path", "plot_path")
            ):
                raise ValueError("uv_archive_requires_saved_source_and_new_destinations")
            raw, digest = self._source(request["path"])
            archived = json.loads(raw)
            params = {k: v for k, v in request["parameters"].items() if k != "experimental_trace"}
            replay = archived_uv(archived, request["path"], digest, params)
            if "experimental_trace" in request["parameters"]:
                attach_absorbance(replay, request["parameters"]["experimental_trace"], self._source,
                                  archived.get("experimental_trace"))
            if request.get("plot_path"):
                try:
                    chart = batch_plot(replay, "sources")
                except ValueError as exc:
                    replay["plot"] = {"status": "blocked", "reason": str(exc)}
                else:
                    replay["plot"] = self._save_plot(request, chart)
            return self._finish(request, replay)
        paired_plot: ScientificPlot | None = None
        export_source: dict[str, Any] | None = None
        if operation == "export_data" and {"plot_series", "plot_ensemble"}.intersection(request.get("parameters") or {}):
            from chem_compute_core.molecular_cycles import archived_populations
            from chem_compute_core.molecular_spectra import (
                archived_nmr,
                archived_vibrations,
                vibrational_archive,
            )

            from chem_compute_ops.molecular_plots import batch_plot, ensemble_plot

            options = request["parameters"]
            spectral = "plot_series" in options
            key = "plot_series" if spectral else "plot_ensemble"
            kind = "nmr" if spectral else "ensemble"
            if ("document" in request or not request.get("path") or request.get("format") != "xlsx"
                    or not request.get("plot_path") or not request.get("output_path")
                    or set(options) != {key, "expected_sha256"}
                    or len({Path(request[k]) for k in ("path", "output_path", "plot_path")}) != 3):
                raise ValueError(f"pinned_{kind}_report_and_distinct_xlsx_plot_paths_required")
            raw, digest = self._source(request["path"])
            original = json.loads(raw)
            if spectral and vibrational_archive(original):
                kind = "vibration"
            if digest != options["expected_sha256"]:
                raise ValueError(f"archived_{kind}_revision_mismatch")
            selection = options[key]
            if spectral:
                document = archived_vibrations(original) if kind == "vibration" else archived_nmr(original)
            else:
                document = archived_populations(original, selection)
            archive = {"path": request["path"], "sha256": digest, "analysis_id": document["analysis_id"],
                       "scope": f"saved_{kind}_only_not_reparsed" if spectral else "saved_comparison_only_not_reparsed",
                       "selection": selection}
            document["archive_source"] = archive
            if kind == "vibration" and document.get("experimental_trace"):
                document["experimental_trace"].update(reading_origin="archived_readings", archive_source=archive)
            paired_plot = batch_plot(document, selection) if spectral else ensemble_plot(document, selection)
            for series in paired_plot.datasets:
                if spectral:
                    series.source.spectrum_parameters["archive_source"] = archive
                else:
                    series.source.field_parameters["archive_source"] = archive
        elif operation == "export_data" and "expected_sha256" in (request.get("parameters") or {}):
            document, digest = self._archive_snapshot(request)
            export_source = {"path": request["path"], "sha256": digest, "analysis_id": document.get("analysis_id")}
            request = {**request, "parameters": {k: v for k, v in request["parameters"].items()
                                                 if k != "expected_sha256"}}
        elif operation == "scene" and "document" not in request:
            raw, digest = self._source(request["path"])
            document = json.loads(raw)
            if (document.get("schema_version") == "chem.compute.molecular-scene.v1"
                    and "frame_index" in (request.get("parameters") or {})):
                if request.get("output_path") and Path(request["output_path"]) == Path(request["path"]):
                    raise ValueError("use_new_mode_view_path")
                return self._finish(request, molecular.mode_view(document, digest, request.get("parameters") or {}))
            if document.get("schema_version") in ("molecular.reaction.v1", "molecular.cycles.v1"):
                from chem_compute_core.molecular_reactions import ensemble_scene

                return self._finish(request, ensemble_scene(
                    document, request["path"], digest, request.get("parameters") or {}, self._source, self.readers,
                ))
        else:
            document = request.get("document") or self._load(request["path"])
        if document.get("schema_version") == molecular.VERSION:
            expected = "analysis." + molecular.identity({key: value for key, value in document.items() if key != "analysis_id"})
            if expected != document.get("analysis_id"):
                raise ValueError("analysis_document_identity_mismatch_save_edited_data_first")
        parameters = request.get("parameters") or {}
        if operation == "slice_export":
            return {"status": "exported", "artifacts": [self._binary(request["output_stem"] + "." + format,
                scalar_analysis.render_slice(document, format=format, dpi=request.get("dpi", 600)))
                for format in request.get("formats", ["png", "pdf"])]}
        if operation in {"render", "animation", "sequence"}:
            scene = MolecularScene.model_validate(document)
            if operation == "animation":
                self._cancelled.clear()
                formats = {"gif": render_animation(scene, cancelled=self._cancelled.is_set, **parameters)}
            elif operation == "sequence":
                if len(scene.frames) > 360:
                    raise ValueError("sequence_frame_limit")
                self._cancelled.clear()
                formats = {}
                for index in range(len(scene.frames)):
                    if self._cancelled.is_set():
                        raise ValueError("sequence_cancelled")
                    formats[f"{index:04d}.png"] = render_scene(scene, format="png", dpi=request.get("dpi", 120), frame_index=index)
            else:
                formats = {format: render_scene(scene, format=format, dpi=request.get("dpi", 600))
                    for format in request.get("formats", ["png", "pdf"])}
            return {"status": "exported", "scene_identity": scene.identity(),
                "artifacts": [self._binary(request["output_stem"] + "." + format, raw) for format, raw in formats.items()]}
        if operation == "plot_export":
            plot = ScientificPlot.model_validate(document)
            return {"status": "exported", **ProjectPlotService(self.files).export(plot,
                output_stem=request["output_stem"], formats=request.get("formats"))}
        if operation == "scene":
            if document.get("schema_version") in ("molecular.reaction.v1", "molecular.cycles.v1"):
                raise ValueError("ensemble_scene_requires_saved_report_path")
            data = document["data"]
            result = MolecularScene(scene_id=document["analysis_id"], atomnos=data["atomnos"],
                frames=data["atomcoords"], source={"analysis_id": document["analysis_id"], **document["source"]}, **parameters).model_dump(mode="json")
        elif operation == "vibration":
            animation = molecular.vibration_frames(document, **parameters)
            result = MolecularScene(scene_id=document["analysis_id"] + ".mode." + str(parameters["mode_index"]),
                atomnos=animation["atomnos"], frames=animation["frames"], source={**animation, "frames": None}).model_dump(mode="json")
        elif operation in {"uv_vis", "raman","ir"}:
            parameters = dict(parameters)
            comparison = parameters.pop("stretch_comparison", None) if operation == "ir" else None
            result = molecular.spectrum(document, kind=operation, **parameters)
            if comparison is not None:
                from chem_compute_core.molecular_stretch import archived_stretch_review

                if not isinstance(comparison, dict) or ("target_masses_u" in comparison) == ("path" in comparison):
                    raise ValueError("choose_saved_right_document_or_target_masses")
                if "path" in comparison and not isinstance(comparison["path"], str):
                    raise ValueError("saved_right_mode_document_required")
                other = self._load(comparison["path"]) if "path" in comparison else None
                for doc in ((document, other) if "path" in comparison else (document,)):
                    if (doc.get("schema_version") != molecular.VERSION or
                            doc.get("analysis_id") != "analysis." + molecular.identity(
                                {k: v for k, v in doc.items() if k != "analysis_id"})):
                        raise ValueError("invalid_stretch_analysis_document")
                if other is not None:
                    result["right_spectrum"] = molecular.spectrum(other, kind="ir", **parameters)
                result["stretch_review"] = archived_stretch_review(document, other, comparison)
            if request.get("plot_path") and result["status"] == "available":
                from chem_compute_ops.molecular_plots import spectrum_plot

                plot = spectrum_plot([{"parser_contract": molecular.VERSION, **document["source"],
                                       **result, "engine": document["engine"]}], result["processing_id"])
                result["plot"] = self._save_plot(request, plot)
            if (operation in {"ir", "raman"} and result["status"] == "available"
                    and request.get("path") and "document" not in request and document.get("schema_version") == molecular.VERSION):
                molecular.link_spectrum_modes(document, request["path"], result)
        elif operation == "orbitals":
            result = molecular.frontier_orbitals(document)
        elif operation in {"tables", "trajectory"}:
            result = getattr(molecular, operation)(document, **parameters)
            if operation == "trajectory" and request.get("plot_path") and "scan_peak_review" in result:
                from chem_compute_ops.molecular_plots import torsion_plot

                result["plot"] = (self._save_plot(request, torsion_plot(result))
                                  if result["scan_peak_review"].get("branches") else
                                  {"status": "blocked", "reason": "verified_dihedral_traverse_required"})
        elif operation == "export_data":
            exported = self._export_data(request, document)
            if export_source is not None:
                exported["archive_source"] = export_source
            if paired_plot is not None:
                exported.update(archive_source=document["archive_source"], plot=self._save_plot(request, paired_plot))
            return {"status": "exported", "result": exported}
        else:
            raise ValueError("unknown_scientific_analysis_operation")
        return self._finish(request, result)

    def _save_plot(self, request: dict[str, Any], plot: ScientificPlot) -> dict[str, Any]:
        # A stale optional plot or a file over the project limit does not
        # invalidate the numerical analysis. Never replace a newer document.
        if request.get("output_path") and Path(request["plot_path"]) == Path(request["output_path"]):
            return {"status": "blocked", "reason": "plot_and_analysis_require_distinct_paths"}
        try:
            saved = ProjectPlotService(self.files).save(
                request["plot_path"], plot, base_sha256=request.get("plot_base_sha256"))
        except ProjectFileError as exc:
            if exc.code not in {"file_revision_conflict", "file_size_limit_exceeded"}:
                raise
            return {"status": "blocked", "reason": exc.code}
        return {"status": "saved", **saved}

    def _finish(self, request: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        if request.get("output_path"):
            receipt = self._save(request["output_path"], result, request.get("base_sha256"))
            if trace := result.get("experimental_trace"):
                receipt["experimental_trace"] = {k: trace[k] for k in ("status", "reason", "source") if k in trace}
            if request.get("plot_path") and "plot" in result:
                receipt["plot"] = result["plot"]
            return receipt
        return {"status": "ok", "result": result}

    def _spectral_projection(self, key, calculate):
        return self._cached_projection("molecular-spectra", key, calculate, require_available=True)

    def _thermal_projection(self, key, calculate):
        return self._cached_projection("molecular-thermochemistry", key, calculate)

    def _cached_projection(
        self, namespace: str, key: str, calculate: Callable[[], dict[str, Any]] | None, *,
        require_available: bool = False,
    ) -> tuple[Any, bool]:
        from chem_compute_ops.project_field_store import ProjectFieldStore

        root = self.files.evidence_root / namespace / self.files.project_identity
        entry = root / (key + ".json")
        try:
            saved = json.loads(entry.read_bytes())
            result = saved["result"]
            if saved["checksum"] == molecular.identity([key, result]):
                return result, True
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            pass
        if calculate is None:
            return None, False
        result = molecular.scientific_json(calculate())
        if not require_available or result["status"] == "available":
            try:
                checksum = molecular.identity([key, result])
                root.mkdir(parents=True, exist_ok=True)
                ProjectFieldStore._write_cache(entry, {"result": result, "checksum": checksum})
            except (OSError, ValueError, TypeError, RecursionError):
                pass
        return result, False

    def _binary(self, path: str, raw: bytes) -> dict[str, Any]:
        return save_binary(self.files, path, raw)

    def _convert_wavefunction(self, request):
        from chem_compute_core.runtime_support import run_process

        engine = request["engine"]
        variable = "CHEM_COMPUTE_ORCA_2MKL_EXECUTABLE" if engine == "orca" else "CHEM_COMPUTE_FORMCHK_EXECUTABLE"
        executable = os.environ.get(variable)
        if not executable or not Path(executable).is_file():
            return {"status": "blocked", "blockers": ["wavefunction_converter_not_configured"], "configuration_variable": variable}
        raw, digest = self._source(request["source_path"])
        task = self._task_source(request, digest=digest)[0] if "task_id" in request else None
        expected_suffix = ".gbw" if engine == "orca" else ".chk"
        if Path(request["source_path"]).suffix.lower() != expected_suffix:
            raise ValueError("wavefunction_converter_requires_" + expected_suffix)
        output_path = request["output_path"]
        root = self.files.evidence_root / "molecular-conversion"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="convert-", dir=root) as directory:
            work = Path(directory)
            (work / ("source" + expected_suffix)).write_bytes(raw)
            args = [executable, "source", "-molden"] if engine == "orca" else [executable, "source.chk", "source.fchk"]
            expected = work / ("source.molden.input" if engine == "orca" else "source.fchk")
            execution = run_process(command=args, workdir=str(work), expected_outputs=[str(expected)],
                timeout_seconds=int((request.get("parameters") or {}).get("timeout_seconds", 120)),
                tool_id="orca_2mkl" if engine == "orca" else "formchk", env_id="configured_local",
                side_effect_level="P2_local_file_write")
            if execution.get("exit_code") != 0 or expected.is_symlink() or not expected.is_file():
                return {"status": "blocked", "blockers": ["wavefunction_conversion_failed"], "execution": execution}
            inspected = multiwfn_backend.inspect_wavefunction(expected)
            payload = expected.read_bytes()
            if hashlib.sha256(payload).hexdigest() != inspected["sourceSha256"]:
                raise ValueError("wavefunction_conversion_output_changed")
            return {"status": "converted", "source_sha256": digest, "execution": execution,
                **({"project_task": task} if task else {}),
                "wavefunction": {**inspected, "sourcePath": output_path, "sourceName": Path(output_path).name},
                "artifact": self._binary(output_path, payload)}

    def _wavefunction(self, request, *, source_snapshot=None):
        # Keep all native inputs in a private snapshot. Native code never reads a mutable project path.
        if source_snapshot is not None:
            raw, digest = source_snapshot
        elif request.get("source_path"):
            raw, digest = self._source(request["source_path"])
        else:
            raw, digest = None, None
        source_descriptor = {"kind": "wavefunction", **(request.get("source_descriptor") or {})}
        task = self._task_source(request, digest=digest)[0] if "task_id" in request else None
        if "projectTask" in source_descriptor:
            raise ValueError("task_binding_requires_project_record")
        if raw is not None and source_descriptor["kind"] == "grid-basin-cube":
            self._check_cube_header(io.BytesIO(raw))
            self._check_cube_domain(request["source_path"], digest)
        if task:
            source_descriptor["projectTask"] = task
        if not isinstance(source_descriptor.get("context", {}), dict):
            raise ValueError("native_source_context_invalid")
        if raw is not None and (
            source_descriptor.get("sourceRevision", digest) != digest
            or source_descriptor.get("context", {}).get("sourceRevision", digest) != digest
        ):
            raise ValueError("native_wavefunction_revision_mismatch")
        if raw is not None and (
            source_descriptor["kind"] not in {"wavefunction", "grid-wavefunction", "grid-basin-cube"}
            or request.get("family") == "hirshfeld"
            or any(key in source_descriptor for key in ("project_path", "sourcePath", "path"))
        ):
            raise ValueError("native_source_path_conflicts_with_descriptor")
        if request.get("family") == "grid" and source_descriptor["kind"] == "structure":
            source_descriptor["kind"] = "grid-structure"
        work_root = self.files.evidence_root / "molecular-native" / self.files.project_identity
        work_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="operation-", dir=work_root) as name:
            work = Path(name)
            source = work / ("source" + Path(request["source_path"]).suffix) if raw is not None else None
            if request["operation"] == "wavefunction":
                if source is not None:
                    source.write_bytes(raw)
                result = multiwfn_backend.inspect_wavefunction(source)
                result["sourcePath"] = request["source_path"]
                result["sourceName"] = Path(request["source_path"]).name
                if task:
                    result["project_task"] = task
                return self._finish(request, result)
            if source is not None:
                source_descriptor["sourcePath"], source_descriptor["sourceRevision"] = str(source), digest
                source_descriptor["sourceName"] = Path(request["source_path"]).name
            elif source_descriptor["kind"] not in {"structure", "grid-structure", "hirshfeld-cluster", "cube-pair"}:
                raise ValueError("wavefunction_source_path_required")
            else:
                source_descriptor["sourceRevision"] = molecular.identity(source_descriptor)
            snapshots = {request["source_path"]: (str(source), digest)} if source is not None else {}
            staged = {source: raw} if source is not None else {}
            remaining_stage_bytes = max(0, (8 << 20) - len(raw or b""))

            def snapshot(project_path, *, grid_input=False):
                nonlocal remaining_stage_bytes
                key = ("grid", project_path) if grid_input else project_path
                if key not in snapshots:
                    content, revision = self._source(project_path)
                    directory = work
                    if grid_input:
                        directory = work / "native" / "grid-inputs-project"
                        directory.mkdir(parents=True, exist_ok=True)
                    target = directory / ("material-" + revision + Path(project_path).suffix)
                    if target not in staged and not target.exists():
                        # Bound pending companion bytes even for a batch of grids.
                        if len(content) <= remaining_stage_bytes:
                            staged[target] = content
                            remaining_stage_bytes -= len(content)
                        else:
                            target.write_bytes(content)
                    snapshots[key] = (str(target), revision)
                return snapshots[key]

            def snapshot_descriptors(value, *, grid_input=False):
                if isinstance(value, dict):
                    value = dict(value)
                    if "project_path" in value:
                        if "sourcePath" in value or "path" in value:
                            raise ValueError("native_material_conflicting_paths")
                        target, revision = snapshot(value.pop("project_path"), grid_input=grid_input)
                        for field in ("sourceRevision", "revision"):
                            if field in value and value[field] != revision:
                                raise ValueError("native_material_revision_mismatch")
                        if grid_input:
                            path = Path(target)
                            size = len(staged[path]) if path in staged else path.stat().st_size
                            if value.get("bytes", size) != size:
                                raise ValueError("native_material_size_mismatch")
                            value.update(sourcePath=target, sourceRevision=revision, bytes=size)
                        else:
                            value.update(path=target, sourceRevision=revision)
                        if "revision" in value:
                            value["revision"] = revision
                    elif "path" in value or "sourcePath" in value:
                        for key in ("path", "sourcePath"):
                            if key in value and not Path(value[key]).resolve().is_relative_to(work):
                                raise ValueError("native_material_requires_project_path")
                    return {key: snapshot_descriptors(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [snapshot_descriptors(item) for item in value]
                return value
            source_descriptor = snapshot_descriptors(source_descriptor)
            companions = dict(request.get("companions") or {})
            for key, specification in list(companions.items()):
                if not isinstance(specification, dict) or "project_path" not in specification:
                    raise ValueError("native_companion_requires_project_path")
                if "path" in specification or "sourcePath" in specification:
                    raise ValueError("native_material_conflicting_paths")
                target, revision = snapshot(specification["project_path"])
                if any(specification[field] != revision for field in ("sourceRevision", "revision") if field in specification):
                    raise ValueError("native_material_revision_mismatch")
                companions[key] = {"path": target, "revision": revision}
            companions = snapshot_descriptors(companions)
            parameters = dict(request.get("parameters") or {})
            if request.get("family") == "grid" and parameters.get("attachments"):
                attachments = parameters["attachments"]
                if not isinstance(attachments, list) or not all(
                    isinstance(item, dict) and "project_path" in item for item in attachments
                ):
                    raise ValueError("native_material_requires_project_path")
                parameters["attachments"] = [snapshot_descriptors(item, grid_input=True) for item in attachments]
            parameters = snapshot_descriptors(parameters)
            analysis_parameters = snapshot_descriptors(request.get("analysis_parameters") or {})
            stable = multiwfn_backend.material_identity
            backend = multiwfn_backend.backend_identity()
            if (request.get("family") == "wavefunction" and parameters.get("method") == "hirshfeld-i"
                    and backend.get("configured") and source is not None):
                source.write_bytes(staged.pop(source))
                backend = multiwfn_backend.with_hirshfeld_references(backend, source)
            cache_root = self.files.evidence_root / "molecular-native-results" / self.files.project_identity
            cache_root.mkdir(parents=True, exist_ok=True)
            cache_key = molecular.identity([
                request.get("family"), request.get("native_operation", "run"),
                request.get("resources"), request.get("artifact_directory"),
                stable(source_descriptor), stable(companions),
                stable(parameters), stable(analysis_parameters), backend,
            ])
            cached = cache_root / (cache_key + ".json")
            if cached.is_file():
                try:
                    entry = json.loads(cached.read_text())
                    saved=entry["outcome"]
                    valid=(entry["checksum"]==molecular.identity([cache_key,saved]) and all(
                        self.files.get(item["path"],content=False).get("hash")==item["sha256"] for item in saved.get("artifacts",[])))
                except (OSError,ValueError,KeyError,TypeError):
                    valid=False
                if valid:
                    response = self._finish(request, {**saved, "analysis_reused": True})
                    return {**response, "analysis_reused": True}
            for target, content in staged.items():
                target.write_bytes(content)
            outcome = multiwfn_backend.run({**request, "operation": request.get("native_operation", "run"),
                "source": source_descriptor, "companions": companions, "parameters": parameters,
                "analysis_parameters": analysis_parameters,
                "_backend_identity": backend}, workspace=work / "native")
            if task:
                outcome["project_task"] = task
            if outcome.get("native_artifact_paths"):
                directory = request.get("artifact_directory") or "04_分析/" + outcome["analysis_id"].replace(".", "_")[:30]
                from chem_compute_ops.project_file_store import ProjectFileError

                paths = [Path(path) for path in outcome.pop("native_artifact_paths")]
                if any(path.stat().st_size > self.files.max_file_bytes for path in paths):
                    raise ProjectFileError("file_size_limit_exceeded", status_code=413)
                current = ""
                for part in Path(directory).parts:
                    current = current + "/" + part if current else part
                    try:
                        self.files.get(current, content=False)
                    except ProjectFileError as exc:
                        if exc.status_code != 404:
                            raise
                        try:
                            self.files.save(current, {"type": "directory"})
                        except ProjectFileError as conflict:
                            if (
                                conflict.status_code != 409
                                or self.files.get(current, content=False).get("type") != "directory"
                            ):
                                raise
                published = {}
                for path in paths:
                    raw_artifact = path.read_bytes()
                    try:
                        artifact = self._binary(directory + "/" + path.name, raw_artifact)
                    except ProjectFileError as exc:
                        if exc.status_code != 409 or request.get("artifact_directory"):
                            raise
                        # Native reports can include changing run metadata for the same inputs.
                        digest = hashlib.sha256(raw_artifact).hexdigest()
                        artifact = self._binary(f"{directory}/{digest}-{path.name}", raw_artifact)
                    published[str(path)] = artifact
                # Cube references point to private copies until publication.
                # Resolve exact paths, including collision-renamed artifacts.
                result = outcome.get("result")
                if isinstance(result, dict):
                    for item in result.get("artifacts", []):
                        for entry in (item, item.get("domain", {})):
                            ref = entry.get("file")
                            if isinstance(ref, dict) and "native_export_path" in ref:
                                saved_file = published.get(ref["native_export_path"])
                                if not saved_file or saved_file["sha256"] != ref.get("sha256"):
                                    raise ValueError("native_export_revision_mismatch")
                                ref["native_export_path"] = saved_file["path"]
                outcome["artifacts"] = list(published.values())
            if outcome["status"] != "blocked":
                from chem_compute_ops.project_field_store import ProjectFieldStore

                ProjectFieldStore._write_cache(cached, {"outcome":outcome,"checksum":molecular.identity([cache_key,outcome])})
                outcome["analysis_reused"] = False
            return self._finish(request, outcome) if outcome["status"] != "blocked" else outcome

    def _export_data(self, request, document):
        format = request.get("format", "json")
        if "optimization_candidate" in (request.get("parameters") or {}):
            from .molecular_summaries import optimization_frame

            target = request["output_path"]
            if format != "xyz" or Path(target).suffix.lower() != ".extxyz":
                raise ValueError("optimization_candidate_requires_extxyz")
            content, origins, settings = optimization_frame(self, request, document)
            receipt = self._binary(target, content)
            return {**receipt, "frame_origins": origins, "candidate_preview_template": {
                "operation": "conformer_inputs", "source_path": target,
                "parameters": {**settings, "review_only": True, "expected_sha256": receipt["sha256"]},
            }}
        if format == "json":
            return self._save(request["output_path"], document, request.get("base_sha256"))
        if format == "xyz":
            from ase import Atoms
            from ase.io import write

            data = document.get("data", document)
            xyz_stream = io.StringIO()
            frames = data.get("atomcoords", data.get("frames"))
            parameters = request.get("parameters") or {}
            if "frame_index" in parameters:
                index = parameters["frame_index"]
                if type(index) is not int or not frames or not 0 <= index < len(frames):
                    raise ValueError("xyz_frame_index_out_of_range")
                frames = [frames[index]]
            origin = document.get("source")
            extrema = parameters.get("mode_extrema", False)
            if type(extrema) is not bool:
                raise ValueError("mode_extrema_requires_boolean")
            if extrema:
                if set(parameters) != {"mode_extrema"} or not isinstance(origin, dict):
                    raise ValueError("choose_reviewed_mode_extrema_only")
                binding = origin.get("mode_binding", {})
                if binding.get("observation") != "printed_negative_mode" or not origin.get("extrema_indices"):
                    raise ValueError("reviewed_negative_mode_with_two_extrema_required")
                # Regenerate the displayed extrema from the pinned source, not editable scene metadata.
                replay = self.execute(dict(
                    operation="vibration", engine=binding["engine"], source_path=binding["path"],
                    segment_index=binding["segment_index"],
                    parameters=dict(mode_binding=binding, mode_index=binding["mode_index"],
                                    frame_count=len(frames), amplitude_angstrom=origin["amplitude_angstrom"]),
                ))
                if replay["status"] != "ok":
                    return replay
                current = replay["result"]
                # Legacy bound scenes predate the derived per-atom display table.
                if "mode_motion" not in origin:
                    current["source"].pop("mode_motion", None)
                if any(current[k] != document.get(k) for k in ("atomnos", "frames", "source")):
                    raise ValueError("reviewed_mode_scene_mismatch")
                indices = current["source"]["extrema_indices"]
            if extrema or (document.get("schema_version") == "chem.compute.molecular-scene.v1"
                    and isinstance(origin, dict) and "review_sha256" in origin and "frame_sources" in origin):
                from chem_compute_core.molecular_candidates import conformer_scene_xyz

                if not extrema:
                    indices = [parameters["frame_index"]] if "frame_index" in parameters else list(range(len(frames)))
                target = request["output_path"]
                content, origins, settings = conformer_scene_xyz(
                    document, indices, extended=Path(target).suffix.lower() == ".extxyz", mode_extrema=extrema,
                )
                receipt = self._binary(target, content)
                return {**receipt, "frame_origins": origins, "candidate_preview_template": {
                    "operation": "conformer_inputs", "source_path": target,
                    "parameters": {**settings, "review_only": True, "expected_sha256": receipt["sha256"]},
                }}
            frames = [frame["coordinates"] if isinstance(frame, dict) else frame for frame in frames]
            if (Path(request["output_path"]).suffix.lower() == ".extxyz"
                    and document.get("schema_version") == "chem.compute.molecular-scene.v1"
                    and isinstance(origin, dict) and "mode_motion" in origin):
                indices = [parameters["frame_index"]] if "frame_index" in parameters else list(range(len(frames)))
                return self._binary(request["output_path"], molecular.mode_scene_extxyz(document, indices))
            write(xyz_stream, [Atoms(numbers=data["atomnos"], positions=frame) for frame in frames], format="extxyz")
            return self._binary(request["output_path"], xyz_stream.getvalue().encode())
        if format == "cube":
            import numpy as np
            from ase import Atoms
            from ase.io.cube import write_cube

            values, origin, steps = scalar_analysis.checked_grid(document, quantitative=True)
            structure = document["structure"]
            atoms = Atoms(symbols=structure.get("symbols"), numbers=structure.get("atomnos"),
                positions=structure["positions"], cell=steps * np.asarray(values.shape)[:, None])
            with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stream:
                write_cube(stream, atoms, data=values, origin=origin,
                    comment="Chem Compute scalar " + str(document.get("unit", "Not provided")))
                stream.seek(0)
                return self._binary(request["output_path"], stream.read().encode())
        if format in {"obj", "ply"}:
            vertices, faces = document["vertices"], document["faces"]
            if format == "obj":
                text = "\n".join(["# Chem Compute mesh; coordinates angstrom",
                    *["v " + " ".join(map(str, row)) for row in vertices],
                    *["f " + " ".join(str(i + 1) for i in row) for row in faces]])
            else:
                text = "\n".join(["ply", "format ascii 1.0", "comment coordinates angstrom",
                    f"element vertex {len(vertices)}", "property float x", "property float y", "property float z",
                    f"element face {len(faces)}", "property list uchar int vertex_indices", "end_header",
                    *[" ".join(map(str, row)) for row in vertices], *["3 " + " ".join(map(str, row)) for row in faces]])
            return self._binary(request["output_path"], (text + "\n").encode())
        if format == "xlsx":
            import openpyxl

            from chem_compute_ops.molecular_export import (
                is_molecular_rate_prediction,
                is_relaxed_scan,
                molecular_sheets,
            )

            if document.get("schema_version") == "chem.compute.scientific-plot.v1":
                from chem_compute_ops.scientific_plot_export import plot_workbook

                book = plot_workbook(document)
                sheet = book.create_sheet()
            else:
                book = openpyxl.Workbook()
                sheet = book.active
            sheet.title = "Scientific data"
            if (
                document.get("schema_version") in (
                    "molecular.cycles.v1", "molecular.crosscheck.v1", "molecular.spectra.v1",
                    "molecular.native.v1", "molecular.reaction.v1", "molecular.summary.v1",
                )
                or document.get("schema_version") == "chem.compute.molecular-scene.v1"
                or "channels" in document or "excited_states" in document
                or ("points" in document and "processing_id" in document)
                or is_relaxed_scan(document)
                or is_molecular_rate_prediction(document)
            ):
                molecular_sheets(book,document)
            sheet.append(["Quantity", "Value", "Unit", "Analysis reference"])
            for key, value in document.get("data", document).items():
                text = json.dumps(value, ensure_ascii=False)
                for index in range(0, max(len(text), 1), 30000):
                    chunk = text[index:index + 30000]
                    sheet.append([key, "'" + chunk if chunk.startswith(("=", "+", "-", "@")) else chunk,
                        str(molecular.UNITS.get(key, "Not provided")), document.get("analysis_id")])
            workbook_stream = io.BytesIO()
            book.save(workbook_stream)
            return self._binary(request["output_path"], workbook_stream.getvalue())
        raise ValueError("unsupported_scientific_data_export")
