from __future__ import annotations

import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path

from chem_mcp_shared import JsonDict, ToolSpec, object_schema


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            "spectroscopy_profile",
            "Return spectroscopy parser/broadening boundaries.",
            object_schema({}),
            spectroscopy_profile,
        ),
        ToolSpec(
            "spectroscopy_parse_gaussian_freq",
            "Preview frequencies and optional IR intensities in the last Gaussian segment only. "
            "For Opt/Freq attribution use visualization_molecular_analysis import then ir; "
            "inspect source.optimization_link before assigning peaks to a parent geometry.",
            io_schema(),
            spectroscopy_parse_gaussian_freq,
        ),
        ToolSpec(
            "spectroscopy_broaden_ir",
            "羟基 H 换成 D? 同模型同介质的 PySCF Hessian: Skill ir_from_dipoles.py isotope_stretch。 先核无约束极小值、质量与模式,只算峰移不沿用强度。"
            "用相同线宽预览 OH 伸缩与指纹区的候选识别峰;缺强度时仅示峰位。 "
            "两个构象的指纹峰有强度时,可传 project_root + computed_ir_files + fwhm 按积分强度分别展宽。"
            "Use one or two project-relative selected-mode receipts from ir_from_dipoles.py instead of peaks. "
            "One file may be pinned by expected_sha256. Supply fwhm if no display width was archived. "
            "overlay=true returns the unweighted selected lines as overlay_document for visualization_scientific_plot. "
            "equal_amounts_preview=true adds an unweighted sum. For a conditional 布居加权 preview instead, "
            "supply equilibrium_scenario: original PySCF gas reaction_free_energies parameters, returned "
            "analysis_id, and mode_sources (two project-relative final result JSON files pinned by the sticks). "
            "Generate Gaussian-broadened IR data on x_min + i*step through x_max inclusive "
            "when aligned. Peak intensities are heights, not integrated areas. "
            "Omitting intensity uses height 1 for a position preview, not predicted IR strength. "
            "Check warnings for peak centers outside the sampled grid. Optional stretch_comparison "
            "screens an isotope shift (氘代伸缩峰): left/right each provide elements, positions_angstrom, "
            "masses_u; right.peaks vs top-level peaks each include every raw vibrational frequency "
            "(cm^-1) and displacement (Cartesian Nx3). Supply bond [i,j] on left and atom_map "
            "(left to right permutation), zero based. Same geometry only.",
            object_schema(
                {
                    "peaks": {"type": "array", "items": {"type": "object"}},
                    "stretch_comparison": {"type": "object"},
                    "project_root": {"type": "string", "minLength": 1},
                    "expected_sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                    "computed_ir_files": {"type": "array", "minItems": 1, "maxItems": 2, "uniqueItems": True,
                                          "items": {"type": "string", "minLength": 1}},
                    "equilibrium_scenario": object_schema({
                        "analysis_id": {"type": "string", "pattern": "^[a-f0-9]{64}$"},
                        "parameters": {"type": "object"},
                        "window_cm1": {"type": "array", "minItems": 2, "maxItems": 2,
                                       "items": {"type": "number"},
                                       "description": "Optional ascending unscaled [low, high] inside the grid. "
                                       "Integrate each weighted Gaussian in this band, not experimental peaks."},
                        "mode_sources": {"type": "array", "minItems": 2, "maxItems": 2, "uniqueItems": True,
                                         "items": {"type": "string", "minLength": 1}},
                    }, required=["analysis_id", "parameters", "mode_sources"]),
                    "overlay": {"type": "boolean", "default": False},
                    "equal_amounts_preview": {"type": "boolean", "default": False},
                    "fwhm": {"type": "number"},
                    "x_min": {"type": "number"},
                    "x_max": {"type": "number"},
                    "step": {"type": "number"},
                }
            ),
            spectroscopy_broaden_ir,
        ),
        ToolSpec(
            "spectroscopy_export_xy",
            "Write finite spectroscopy XY pairs to CSV without truncating extra columns.",
            object_schema(
                {
                    "xy": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 2,
                            "items": {"type": "number"},
                        },
                    },
                    "output_path": {"type": "string"},
                },
                required=["xy", "output_path"],
            ),
            spectroscopy_export_xy,
        ),
        ToolSpec(
            "spectroscopy_compare_experiment",
            "红外测量表与理论计算峰按波数对照。两条件峰位移动用 experimental_pair。实测光谱与构象峰重叠用 overlay=true, "
            "experimental_csv (吸光度或明确换算的透过率) + 1-4 个 computed_ir_files 生成叠图文档,交 visualization_scientific_plot 导出。"
            "For apparent peak shifts, use experimental_pair and computed_ir_files instead of one CSV or overlay. "
            "Compare peak positions. Optional overlay returns selected modes only (separate relative scales, "
            "not populations). Supply experimental_peaks or project_root + experimental_csv "
            "(UTF-8 wavenumber_cm1,absorbance or wavenumber_cm1,transmittance; strict interior extrema). "
            "Transmittance valleys only unless overlay=true and transmittance_to_absorbance explicitly "
            "declares percent or fraction. Converts positive T by -log10(T fraction), no baseline correction. "
            "Use computed_peaks or computed_ir_files (project-relative selected-mode JSON from "
            "ir_from_dipoles.py, raw replay or {replay,xy}; not arbitrary scaled XY curves). "
            "Optional frequency_scale multiplies computed positions only. All candidate indices within "
            "tolerance are zero based; proximity is not a unique assignment. Zero tolerance means exact.",
            object_schema(
                {
                    "overlay": {"type": "boolean", "default": False},
                    "transmittance_to_absorbance": {"type": "string", "enum": ["fraction", "percent"]},
                    "computed_ir_files": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                                          "items": {"type": "string", "minLength": 1}},
                    "computed_peaks": {"type": "array", "items": {"type": "object"}},
                    "project_root": {"type": "string", "minLength": 1},
                    "experimental_csv": {"type": "string", "minLength": 1},
                    "experimental_pair": {
                        "type": "array", "minItems": 2, "maxItems": 2,
                        "description": "Ordered CSV conditions A,B. Same signal and grid; isolate one extremum per "
                                       "table. B-A is apparent displacement only, not a mode assignment.",
                        "items": object_schema({"path": {"type": "string", "minLength": 1},
                                                "condition": {"type": "string", "minLength": 1, "maxLength": 120}},
                                               required=["path", "condition"]),
                    },
                    "frequency_scale": {"type": "number", "exclusiveMinimum": 0},
                    "experimental_peaks": {"type": "array", "items": {"type": "number"}},
                    "tolerance": {"type": "number", "minimum": 0, "default": 25.0},
                }
            ),
            spectroscopy_compare_experiment,
        ),
    ]


def io_schema() -> JsonDict:
    return object_schema({"path": {"type": "string"}, "text": {"type": "string"}})


def spectroscopy_profile(_arguments: JsonDict) -> JsonDict:
    return boundary(
        {"tools": [tool.name for tool in tools()]}, status="ok", side_effect_level="P0_readonly"
    )


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        number = float(value.replace("D", "E").replace("d", "e") if isinstance(value, str) else value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def spectroscopy_parse_gaussian_freq(arguments: JsonDict) -> JsonDict:
    text = str(arguments.get("text") or "")
    if arguments.get("path"):
        path = Path(str(arguments["path"])).resolve()
        text = path.read_text(encoding="utf-8", errors="replace")
    from chem_compute_gaussian.log_segments import GaussianLogBoundary

    scope = GaussianLogBoundary()
    peaks = []
    current = []
    for line in text.splitlines():
        if scope.consume_line(line):
            peaks, current = [], []
        if scope.terminated:
            current = []
            continue
        if match := re.match(r"\s*Frequencies\s+-{2,}\s+(.*)", line):
            values = match.group(1).split()
            current = [{"frequency": _number(item), "intensity": None} for item in values]
            peaks.extend(current)
        if current and (match := re.match(r"\s*IR Inten\s+-{2,}\s+(.*)", line)):
            values = match.group(1).split()
            for peak, intensity in zip(current, values, strict=False):
                peak["intensity"] = _number(intensity)
            current = []
    return boundary(
        {"peaks": peaks, "peak_count": len(peaks),
         "segment_index": scope.segment_count - 1, "segment_count": scope.segment_count,
         "warnings": ["last_segment_only_no_optimization_assignment"] if scope.segment_count > 1 else []},
        status="ok", side_effect_level="P0_readonly",
    )


class _ScenarioError(ValueError):
    """Only expose a fixed diagnosis, never source data or file errors."""


def _ir_scenario(root, spec, modes):
    """Replay the pinned gas RRHO analysis; bind each stick via its own final mode source."""
    from chem_compute_campaign.external_observation import fragment_hash
    from chem_compute_campaign.pyscf_ensemble import ensemble_reader
    from chem_compute_core.molecular_reactions import reaction_batch

    def source(path):
        extension = Path(path).suffix.lower()[1:]
        if extension not in {"log", "txt", "out"}:
            raise ValueError("thermal log required")
        raw = _ir_bytes(root, path, extension)
        return raw, hashlib.sha256(raw).hexdigest()

    params = spec["parameters"]
    version, reader = ensemble_reader(params)
    species, = params["species"].values()
    if (len(species["conformers"]) != 2 or len(spec["mode_sources"]) != 2
            or any(type(c.get("degeneracy")) is not int or c["degeneracy"] < 1 for c in species["conformers"])):
        raise _ScenarioError("two_conformers_with_explicit_degeneracies_required")
    report = reaction_batch("pyscf", version, params, source, reader)
    if report["status"] != "complete" or report["analysis_id"] != spec["analysis_id"]:
        raise _ScenarioError("complete_population_and_original_analysis_id_required")
    records = {}
    for path in spec["mode_sources"]:
        raw = _ir_bytes(root, path, "json")
        records[hashlib.sha256(raw).hexdigest()] = json.loads(raw)
    remaining = {r["segment"]["fragment_sha256"]: r for r in report["conformers"]}
    rows = []
    for mode in modes:
        matches = records.keys() & set(mode["input_digests"])
        if len(matches) != 1:
            raise _ScenarioError("one_pinned_mode_source_per_stick_required")
        digest, = matches
        record = records[digest]
        final = record["final"]
        row = remaining.pop(fragment_hash(final), None)
        model = dict(method=params["method"], basis=params["basis"], charge=species["charge"], spin=0)
        frequencies = record["frequencies_cm1"]
        if (not row or row["status"] != "used" or record["converged"] is not True or mode["model"] != model
                or any(record[key] != model[key] for key in ("method", "basis"))
                or mode["total_modes"] != len(frequencies)
                or not math.isclose(mode["raw"], frequencies[mode["mode_1based"]-1], rel_tol=0, abs_tol=1e-4)
                or not all(math.isclose(a, b, rel_tol=0, abs_tol=1e-4)
                           for a, b in zip(row["frequencies_cm1"], frequencies, strict=True))):
            raise _ScenarioError("check_unique_final_geometry_model_and_frequencies")
        rows.append(dict(ir_sha256=mode["sha256"], mode_source_sha256=digest, thermal_sha256=row["sha256"],
                         mode_1based=mode["mode_1based"], wavenumber_cm1=mode["raw"], km_mol=mode["km_mol"],
                         degeneracy=row["degeneracy"], weight=row["weight"],
                         weighted_km_mol=mode["km_mol"]*row["weight"]))
    return dict(analysis_id=report["analysis_id"], conditions=report["conditions"], rows=rows,
                limitation="Conditional equilibrium of two supplied minima only; degeneracies are inputs, not inferred.")


def _broaden_selected_modes(arguments):
    """Replay one or two selected sticks on one grid. Never reuse a height at a new width."""
    from itertools import pairwise

    def block(reason):
        return boundary({"blockers": [reason]}, status="BLOCK", side_effect_level="P0_readonly")

    count = len(arguments.get("computed_ir_files", []))
    if count == 1 and (arguments.get("equal_amounts_preview") or "equilibrium_scenario" in arguments):
        return block("two_selected_modes_required_for_mixture")
    if ("peaks" in arguments or "stretch_comparison" in arguments
            or (count != 1 and (count != 2 or "fwhm" not in arguments or "expected_sha256" in arguments))):
        return block("two_selected_mode_files_and_common_fwhm_required")
    if count == 1:
        try:
            mode = _ir_mode(arguments.get("project_root"), arguments["computed_ir_files"][0], allow_area_only=True)
        except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError):
            return block("unscaled_selected_mode_json_required")
        modes = [dict(mode, scaled=mode["raw"])]
    else:
        source = spectroscopy_compare_experiment({
            key: arguments[key] for key in ("computed_ir_files", "project_root") if key in arguments
        })
        if source["status"] != "ok":
            return source
        modes = source["computed_positions"]
    if "expected_sha256" in arguments and modes[0]["sha256"] != arguments["expected_sha256"]:
        return block("selected_ir_receipt_changed")
    if count == 2 and modes[0]["model"] != modes[1]["model"]:
        return block("review_model_and_state_before_comparing_strengths")
    if modes[0]["fwhm_cm1"] is None and "fwhm" not in arguments:
        return block("explicit_display_fwhm_required")
    width = float(arguments.get("fwhm", modes[0]["fwhm_cm1"]))
    if not math.isfinite(width) or width <= 0:
        return block("invalid_spectrum_grid")
    grid = {key: arguments[key] for key in ("fwhm", "step", "x_min", "x_max") if key in arguments}
    grid["fwhm"] = width
    warnings = ["selected_modes_only_not_full_spectra"]
    result = dict(spectra=[], fwhm_cm1=width, area_unit="km/mol", density_unit="km/mol per cm^-1",
                  frequency_scale=1, normalized=False, population_inferred=False, warnings=warnings)
    scenario = "equilibrium_scenario" in arguments
    if scenario:
        if arguments.get("equal_amounts_preview"):
            return block("choose_equal_amounts_or_conditional_equilibrium")
        try:
            result["equilibrium_scenario"] = _ir_scenario(
                arguments["project_root"], arguments["equilibrium_scenario"], modes)
        except _ScenarioError as exc:
            return block(str(exc))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, OSError, ArithmeticError, RecursionError):
            return block("verify_pinned_pyscf_ensemble_degeneracies_and_unique_final_mode_sources")
        warnings.append("conditional_weights_not_observed_populations")
    adequate_grid = True
    for mode in modes:
        height = mode["km_mol"] / width / math.sqrt(math.pi/(4*math.log(2)))
        curve = spectroscopy_broaden_ir(dict(grid, peaks=[dict(frequency=mode["raw"], intensity=height)]))
        if curve["status"] != "ok":
            return curve
        xy = curve["xy"]
        area = sum((b[0]-a[0])*(a[1]+b[1])/2 for a, b in pairwise(xy))
        if not math.isfinite(area):
            return block("invalid_spectrum_grid")
        if (curve["warnings"] or not math.isclose(area, mode["km_mol"], rel_tol=1e-3)
                or arguments.get("step", 2) > width/5):
            adequate_grid = False
        result["spectra"].append(dict(mode, archived_fwhm_cm1=mode["fwhm_cm1"], fwhm_cm1=width,
                                      peak_height=height, sampled_area_km_mol=area, xy=xy))
    if not adequate_grid:
        warnings.append("check_window_and_sampling_before_counting_maxima")
    elif scenario or arguments.get("equal_amounts_preview"):
        a, b = result["spectra"]
        weights = [r["weight"] for r in result["equilibrium_scenario"]["rows"]] if scenario else [1, 1]
        xy = [[x, u*weights[0]+v*weights[1]] for (x, u), (_, v) in zip(a["xy"], b["xy"], strict=True)]
        if not all(math.isfinite(y) for _, y in xy):
            return block("invalid_spectrum_peak")
        maxima = [xy[i][0] for i in range(1, len(xy)-1) if xy[i-1][1] < xy[i][1] > xy[i+1][1]]
        if scenario:
            scenario_result = result["equilibrium_scenario"]
            scenario_result.update(xy=xy, strict_maxima_cm1=maxima)
            if "window_cm1" in arguments["equilibrium_scenario"]:
                lo, hi = arguments["equilibrium_scenario"]["window_cm1"]
                if not xy[0][0] <= lo < hi <= xy[-1][0]:
                    return block("ascending_window_inside_ir_grid_required")
                scenario_result["window_cm1"] = [lo, hi]
                scale = 2 * math.sqrt(math.log(2)) / width
                for row in scenario_result["rows"]:
                    center = row["wavenumber_cm1"]
                    # Integrate the unit-area Gaussian. Reflect the left tail to
                    # avoid subtracting two values rounded to 2 in erfc.
                    left, right = (lo-center)*scale, (hi-center)*scale
                    if right < 0:
                        left, right = -right, -left
                    row["window_km_mol"] = row["weighted_km_mol"] * (math.erfc(left)-math.erfc(right))/2
                warnings.append("selected_mode_window_not_experimental_assignment")
        else:
            result["equal_amounts_preview"] = dict(
                xy=xy, strict_maxima_cm1=maxima,
                limitation="One unit of each selected line only; sampled maxima do not establish detectability.")
            warnings.append("hypothetical_equal_amounts_not_populations")
    if arguments.get("overlay"):
        if scenario:
            warnings.append("overlay_requires_unweighted_selected_lines")
        elif not adequate_grid or len(result["spectra"][0]["xy"]) > 10000:
            warnings.append("review_overlay_window_and_grid")
        else:
            result["overlay_document"] = _selected_ir_plot(result)
    return boundary(result, status="ok", side_effect_level="P0_readonly")


def _selected_ir_plot(result):
    """Keep the interpretation on the exported figure as well as on each archived series."""
    from chem_compute_core.scientific_plot import ScientificPlot

    unit = result["density_unit"]
    datasets = []
    for i, curve in enumerate(result["spectra"], 1):
        params = {k: v for k, v in curve.items() if k != "xy"}
        params.update(frequency_scale=1, area_unit="km/mol", shape="Gaussian", normalized=False,
                      population_weighted=False, experimental_data_included=False)
        datasets.append(dict(
            dataset_id=f"calc-{i}", x_unit="cm^-1", y_unit=unit,
            label=(f"{i} · mode {curve['mode_1based']}/{curve['total_modes']} · "
                   f"{curve['raw']:.1f} cm⁻¹ · {curve['km_mol']:.3g} km/mol"),
            style=dict(width_pt=2, dash="solid" if i == 1 else "dash"),
            points=[dict(x=x, y=y) for x, y in curve["xy"]],
            source=dict(source_ref=dict(path=curve["path"]), source_sha256=curve["sha256"],
                        spectrum_parameters=params, data_note="Selected mode only; no experiment or population weights."),
        ))
    high = max(s["peak_height"] for s in result["spectra"]) or 1
    scope = "1 selected mode" if len(datasets) == 1 else "selected modes"
    plot = ScientificPlot(
        figure_id="ir-selected-theory", kind="spectrum", datasets=datasets,
        title=f"Computed IR only · {scope} · unscaled · FWHM {result['fwhm_cm1']:g} cm⁻¹",
        x_axis=dict(label="Wavenumber", unit="cm^-1", reverse=True),
        y_axis=dict(label="Unweighted density", unit=unit, bounds=[-.04*high, 1.35*high]),
        style=dict(frame="full", legend_position="upper left",
                   tick_font=dict(size_pt=18, family="DejaVu Sans"),
                   legend_font=dict(size_pt=14, family="DejaVu Sans"),
                   axis_font=dict(size_pt=14, family="DejaVu Sans"),
                   title_font=dict(size_pt=14, family="DejaVu Sans")),
    )
    return plot.model_dump(mode="json", exclude_unset=True)


def spectroscopy_broaden_ir(arguments: JsonDict) -> JsonDict:
    if ("computed_ir_files" in arguments or "equilibrium_scenario" in arguments or "expected_sha256" in arguments
            or arguments.get("equal_amounts_preview") or arguments.get("overlay")):
        return _broaden_selected_modes(arguments)
    peaks = [dict(peak) for peak in arguments.get("peaks") or []]
    fwhm = float(arguments.get("fwhm", 20.0))
    sigma = fwhm / 2.35482
    x_min = float(arguments.get("x_min", 0.0))
    x_max = float(arguments.get("x_max", 4000.0))
    step = float(arguments.get("step", 2.0))
    if (
        not all(math.isfinite(v) for v in (fwhm, x_min, x_max, step))
        or sigma <= 0
        or step <= 0
        or x_max < x_min
    ):
        return boundary(
            {"blockers": ["invalid_spectrum_grid"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    # Use the requested decimal grid for both the budget and coordinates.
    # Binary subtraction/division can drop an aligned endpoint (0.3 / 0.1).
    start, stop, spacing = (Decimal(str(v)) for v in (x_min, x_max, step))
    count_ratio = (stop - start) / spacing
    if (
        count_ratio >= 100_000
        or (int(count_ratio) + 1) * max(1, len(peaks)) > 10_000_000
    ):
        return boundary(
            {"blockers": ["spectrum_work_budget_exceeded"]},
            status="BLOCK",
            side_effect_level="P0_readonly",
        )
    values = [(_number(p.get("frequency")), _number(p.get("intensity", 1))) for p in peaks]
    if any(f is None or intensity is None for f, intensity in values):
        return boundary(
            {"blockers": ["invalid_spectrum_peak"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    xy = []
    for index in range(int(count_ratio) + 1):
        x = float(start + index * spacing)
        if xy and x <= xy[-1][0]:
            return boundary(
                {"blockers": ["invalid_spectrum_grid"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        y = 0.0
        for freq, intensity in values:
            z = (x - freq) / sigma
            y += intensity * math.exp(-0.5 * z * z)
        if not math.isfinite(y):
            return boundary(
                {"blockers": ["invalid_spectrum_peak"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        xy.append([x, y])
    # Preserve exploratory curves, but distinguish supplied intensities (even zero)
    # from placeholders and report peaks whose centers are outside the actual grid.
    result = {"xy": xy, "point_count": len(xy), "warnings": []}
    for warning, indices in (
        ("missing_intensity_unit_height_preview",
         (i for i, peak in enumerate(peaks) if "intensity" not in peak)),
        ("peak_center_outside_sampled_grid",
         (i for i, (freq, _) in enumerate(values) if not xy[0][0] <= freq <= xy[-1][0])),
    ):
        sample = []
        count = 0
        for count, index in enumerate(indices, 1):
            if count <= 16:
                sample.append(index)
        if count:
            result["warnings"].append(warning)
            result[warning] = {"count": count, "first_indices_zero_based": sample}
    if "stretch_comparison" in arguments:
        from chem_compute_core.molecular_stretch import stretch_review

        spec = arguments["stretch_comparison"]
        try:
            other = spec["right"]["peaks"]
            if not isinstance(other, list) or not other or not all(isinstance(p, dict) for p in other):
                raise ValueError("right_peaks_required")
            result["right_spectrum"] = spectroscopy_broaden_ir(
                dict(peaks=other, x_min=x_min, x_max=x_max, step=step, fwhm=fwhm)
            )
            if result["right_spectrum"]["status"] != "ok":
                raise ValueError("right_spectrum_unavailable")
            result["stretch_review"] = stretch_review(peaks, spec)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
            result["warnings"].append("stretch_not_assigned")
            reason = f"missing_field:{exc.args[0]}" if isinstance(exc, KeyError) else str(exc)
            result["stretch_review"] = dict(status="unassigned", reason=reason)
    return boundary(result, status="ok", side_effect_level="P0_readonly")


def spectroscopy_export_xy(arguments: JsonDict) -> JsonDict:
    path = Path(str(arguments["output_path"])).resolve()
    lines = ["x,y"]
    for row in arguments.get("xy") or []:
        if not isinstance(row, (list, tuple)) or len(row) != 2 or any(
            isinstance(v, str) or _number(v) is None for v in row
        ):
            return boundary(
                {"blockers": ["invalid_spectrum_xy"]}, status="BLOCK", side_effect_level="P0_readonly"
            )
        lines.append(f"{row[0]},{row[1]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except FileExistsError:
        return boundary(
            {"blockers": ["local_output_exists"]}, status="BLOCK", side_effect_level="P0_readonly"
        )
    return boundary(
        {"output_path": str(path), "output_refs": [str(path)]},
        status="ok",
        side_effect_level="P1_local_file_write",
    )


def _ir_bytes(root: str, path: str, extension: str) -> bytes:
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore

    if not root or Path(path).suffix.lower() != "." + extension or Path(path).is_absolute() or ".." in Path(path).parts:
        raise ValueError(f"project_relative_ir_{extension}_required")
    app = ProjectApplication(root)
    files = ProjectFileStore(app.project_root, app.authority_context["evidence_root"],
                             durable_store=app.durable_store, protection_snapshot=app.protection_snapshot)
    with files.open_binary(path) as stream:
        raw = stream.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError(f"ir_{extension}_size_limit")
    return raw


def _ir_csv(root: str, path: str) -> tuple[list[float], JsonDict, list[tuple[float, float]]]:
    from itertools import pairwise
    from operator import gt, lt

    raw = _ir_bytes(root, path, "csv")
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines or lines[0] not in ("wavenumber_cm1,absorbance", "wavenumber_cm1,transmittance"):
        raise ValueError("ir_csv_wavenumber_cm1_and_signal_header_required")
    signal = lines[0].split(",")[1]
    points = []
    for line in lines[1:]:
        pair = line.split(",")
        if len(pair) != 2 or (x := _number(pair[0])) is None or x <= 0 or (y := _number(pair[1])) is None:
            raise ValueError("invalid_ir_csv_point")
        points.append((x, y))
    if len(points) < 3:
        raise ValueError("strictly_monotone_ir_grid_required")
    ascending = points[0][0] < points[-1][0]
    if any((a[0] >= b[0] if ascending else a[0] <= b[0]) for a, b in pairwise(points)):
        raise ValueError("strictly_monotone_ir_grid_required")
    more_extreme = gt if signal == "absorbance" else lt
    indices = [i for i in range(1, len(points)-1)
               if more_extreme(points[i][1], points[i-1][1]) and more_extreme(points[i][1], points[i+1][1])]
    if len(indices) > 10_000:
        raise ValueError("narrow_peak_comparison_window")
    return [points[i][0] for i in indices], dict(
        path=path, sha256=hashlib.sha256(raw).hexdigest(), signal=signal, unit="cm^-1",
        selection="strict_interior_extrema_no_smoothing", csv_lines=[i+2 for i in indices],
    ), points


def _ir_mode(root: str, path: str, *, allow_area_only=False) -> JsonDict:
    """Read only the unscaled stick in a selected-mode Skill receipt, never a sampled maximum."""
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate IR field")
        return dict(pairs)

    raw = _ir_bytes(root, path, "json")
    doc = json.loads(raw, object_pairs_hook=unique)
    record = doc["replay"] if set(doc) == {"replay", "xy"} else doc
    # Strict archive shape: in particular do not silently ignore a scaling or units override.
    if (set(record) - {"broaden_arguments"} != {"scope", "lines", "total_modes", "area_unit", "model",
                                              "sha256", "normalized", "population_weighted"}
            or record["scope"] != "selected_mode_only" or record["area_unit"] != "km/mol"
            or record["normalized"] is not False or record["population_weighted"] is not False):
        raise ValueError("raw selected mode required")
    line, = record["lines"]
    model, hashes = record["model"], record["sha256"]
    mode, count = line["mode_1based"], record["total_modes"]
    freq, area = line["frequency"], line["km_mol"]
    width = None
    if "broaden_arguments" in record or not allow_area_only:
        curve = record["broaden_arguments"]
        peak, = curve["peaks"]
        width = curve["fwhm"]
        if (set(curve) != {"peaks", "fwhm"} or set(peak) != {"frequency", "intensity"}
                or peak["frequency"] != freq or type(peak["frequency"]) not in (int, float)
                or not all(type(a) in (int, float) and math.isfinite(a) for a in (area, width, peak["intensity"]))
                or width <= 0 or not math.isclose(peak["intensity"] * width * math.sqrt(math.pi / (4 * math.log(2))), area)):
            raise ValueError("inconsistent IR display width")
    if (set(line) != {"mode_1based", "frequency", "km_mol"}
            or type(mode) is not int or type(count) is not int or not 1 <= mode <= count
            or not all(type(a) in (int, float) and math.isfinite(a) for a in (freq, area))
            or freq <= 0 or area < 0
            or set(model) != {"method", "basis", "charge", "spin"}
            or not all(isinstance(model[k], str) and 0 < len(model[k]) <= 128 for k in ("method", "basis"))
            or any(type(model[k]) is not int for k in ("charge", "spin"))
            or not isinstance(hashes, dict) or len(hashes) not in (4, 5)
            or not all(re.fullmatch("[0-9a-f]{64}", value) for value in hashes.values())):
        raise ValueError("inconsistent IR receipt")
    return dict(path=path, sha256=hashlib.sha256(raw).hexdigest(), model=model, mode_1based=mode,
                input_digests=sorted(hashes.values()), total_modes=count, raw=freq, unit="cm^-1",
                km_mol=area, fwhm_cm1=width, scope=record["scope"])


def _duplicate_ir_mode(positions):
    # A replay with or without sampled XY (or a new display width) is still
    # one calculated mode. Mode numbers alone are local to each calculation.
    return len({(tuple(p["input_digests"]), p["mode_1based"]) for p in positions}) != len(positions)


def _ir_overlay(trace, samples, positions, scale, conversion):
    """Shape comparison on separate relative scales, without reusing archived sampled maxima."""
    from itertools import pairwise

    from chem_compute_core.scientific_plot import ScientificPlot

    if len(positions) > 4:
        raise ValueError("overlay_select_up_to_four_modes")
    if len(samples) > 10000:
        raise ValueError("narrow_overlay_window_without_resampling")
    parameters = dict(signal="absorbance", sampling="original_csv")
    label = "CSV absorbance / own maximum"
    if trace["signal"] == "transmittance":
        if not conversion:
            raise ValueError("overlay_requires_absorbance_not_transmittance")
        divisor = {"percent": 100, "fraction": 1}[conversion]
        if any(not 0 < y/divisor <= 1 for _, y in samples):
            raise ValueError("check_transmittance_scale_saturation_and_baseline")
        parameters.update(raw_transmittance=[y for _, y in samples], transmittance_unit=conversion,
                          conversion="-log10(T fraction)", baseline_corrected=False)
        samples = [(x, -math.log10(y/divisor)) for x, y in samples]
        label = "CSV -log10(" + ("T%/100" if divisor == 100 else "T fraction") + ") / own maximum"
    reference = max(y for _, y in samples)
    heights = [p["km_mol"] / p["fwhm_cm1"] / math.sqrt(math.pi / (4 * math.log(2))) for p in positions]
    maximum = max(heights)
    if not math.isfinite(maximum) or min(reference, maximum) <= 0:
        raise ValueError("positive_finite_overlay_maxima_required")

    def series(key, label, record, parameters, points, **style):
        return dict(dataset_id=key, label=label, x_unit="cm^-1", y_unit="relative", points=points,
                    style=dict(width_pt=2, **style), source=dict(source_sha256=record["sha256"],
                        source_ref=dict(path=record["path"]), spectrum_parameters=parameters))

    datasets = [series("csv", label, trace, dict(parameters, divisor=reference),
                       [dict(x=x, y=y/reference) for x, y in samples], color="#222222", dash="dash-dot")]
    for i, (p, height) in enumerate(zip(positions, heights, strict=True)):
        width, center = p["fwhm_cm1"], p["scaled"]
        # Symmetric display window per line; always sample the exact scaled center.
        curve = spectroscopy_broaden_ir(dict(peaks=[dict(frequency=0, intensity=height/maximum)],
                                             x_min=-4, x_max=4, step=0.05, fwhm=1))
        points = [dict(x=center+x*width, y=y) for x, y in curve["xy"]]
        if any(b["x"] <= a["x"] for a, b in pairwise(points)):
            raise ValueError("invalid_overlay_grid")
        label = f"Calc {i+1} · mode {p['mode_1based']}/{p['total_modes']} · {center:.1f} cm⁻¹ · FWHM {width:g} cm⁻¹"
        datasets.append(series(f"calc-{i+1}", label, p,
                               dict(**p, frequency_scale=scale, shape="Gaussian", area_unit="km/mol",
                                    population_weighted=False, common_height_divisor=maximum,
                                    height_unit="km/mol per cm^-1"), points, dash="dash" if i % 2 else "solid"))
    low = min(-0.05, min(y for _, y in samples)/reference)
    high = 1 + (1-low) * (0.12 + 0.10 * len(positions))
    plot = ScientificPlot(figure_id="ir-selected-mode-overlay", kind="spectrum",
                          title=f"Selected IR modes · frequency scale {scale:g} · unweighted Gaussians",
                          x_axis=dict(label="Wavenumber", unit="cm^-1", reverse=True),
                          y_axis=dict(label="CSV and theory scaled separately", unit="relative", bounds=[low, high]),
                          style=dict(frame="full", legend_position="upper left",
                                     tick_font=dict(size_pt=18, family="DejaVu Sans"),
                                     legend_font=dict(size_pt=15 if conversion else 11, family="DejaVu Sans"),
                                     axis_font=dict(size_pt=15, family="DejaVu Sans"),
                                     title_font=dict(size_pt=14, family="DejaVu Sans")),
                          datasets=datasets)
    return plot.model_dump(mode="json", exclude_unset=True)


def _ir_pair(root, pair):
    """Keep the CSV evidence in condition order, independent of the scan direction."""
    if len(pair) != 2 or len({row["condition"].strip() for row in pair if row["condition"].strip()}) != 2:
        raise ValueError("two_distinct_condition_labels_required")
    traces, grids, peaks = [], [], []
    for row in pair:
        values, trace, samples = _ir_csv(root, row["path"])
        if len(values) != 1:
            raise ValueError("isolate_one_strict_extremum_per_condition")
        if trace["signal"] == "transmittance" and any(not 0 < y <= 100 for _, y in samples):
            raise ValueError("check_transmittance_scale_saturation_and_baseline")
        axis = [x for x, _ in samples]
        grids.append(axis if axis[0] < axis[-1] else axis[::-1])
        traces.append(dict(trace, condition=row["condition"], ascending=axis[0] < axis[-1]))
        peaks.extend(values)
    if traces[0]["sha256"] == traces[1]["sha256"]:
        raise ValueError("duplicate_ir_trace_check_condition_sources")
    if grids[0] != grids[1] or traces[0]["signal"] != traces[1]["signal"]:
        raise ValueError("check_common_ir_grid_and_signal")
    return peaks, traces


def _ir_shift(matches, computed):
    candidates = [m["candidate_indices"] for m in matches]
    nearest = []
    for row in matches:
        distance = abs(row["delta"])
        ties = [i for i in row["candidate_indices"]
                if math.isclose(abs(computed[i] - row["experimental"]), distance, abs_tol=1e-9)]
        nearest.append(ties[0] if len(ties) == 1 else None)
    return dict(apparent_shift_cm1=matches[1]["experimental"] - matches[0]["experimental"],
                direction="second_minus_first", nearest_indices=nearest,
                nearest_candidate_switched=None if None in nearest else nearest[0] != nearest[1],
                shared_candidate_indices=sorted(set(candidates[0]).intersection(candidates[1])),
                unique_assignment=False, normalized=False, calibration_verified=False,
                limitation="Changing relative strengths of overlapping bands can move a maximum at fixed centers. "
                           "Check calibration, resolution and baseline before attributing any shift.")


def spectroscopy_compare_experiment(arguments: JsonDict) -> JsonDict:
    raw = [_number(row.get("frequency")) for row in arguments.get("computed_peaks") or []]
    experimental = [_number(value) for value in arguments.get("experimental_peaks") or []]
    tolerance = _number(arguments.get("tolerance", 25.0))
    scale = _number(arguments.get("frequency_scale", 1.0))

    def block(reason):
        return boundary({"blockers": [reason]}, status="BLOCK", side_effect_level="P0_readonly")

    if tolerance is None or tolerance < 0 or None in raw or None in experimental or scale is None or scale <= 0:
        return block("invalid_peak_comparison")
    positions = []
    warnings = []
    if "computed_ir_files" in arguments:
        if "computed_peaks" in arguments:
            return block("choose_one_computed_source")
        for i, path in enumerate(arguments["computed_ir_files"]):
            try:
                positions.append(_ir_mode(arguments.get("project_root"), path))
            except (KeyError, TypeError, ValueError, OSError, OverflowError, RecursionError):
                return {**block("unscaled_selected_mode_json_required"), "invalid_computed_index": i}
        if _duplicate_ir_mode(positions):
            return block("duplicate_ir_receipt")
        raw = [p["raw"] for p in positions]
        warnings.append("selected_modes_only_not_full_spectra")
        if any(p["model"] != positions[0]["model"] for p in positions):
            warnings.append("different_electronic_models_or_states")
        if len({p["fwhm_cm1"] for p in positions}) > 1:
            warnings.append("different_display_widths")
    computed = [v * scale for v in raw]
    if not all(math.isfinite(v) for v in computed):
        return block("invalid_peak_comparison")
    result = dict(frequency_scale=scale, tolerance=tolerance, population_inferred=False)
    if positions:
        for p, value in zip(positions, computed, strict=True):
            p["scaled"] = value
        overlaps = [[i, j] for i, a in enumerate(positions) for j, b in enumerate(positions) if i < j
                    and abs(a["scaled"] - b["scaled"]) <= (a["fwhm_cm1"] + b["fwhm_cm1"]) / 2]
        if overlaps:
            warnings.append("display_fwhm_windows_overlap")
            result["overlapping_indices"] = overlaps
    if "experimental_pair" in arguments:
        if (not positions or "experimental_csv" in arguments or "experimental_peaks" in arguments
                or arguments.get("overlay") or "transmittance_to_absorbance" in arguments):
            return block("pair_requires_only_two_csv_sources_and_computed_ir_files")
        if "different_electronic_models_or_states" in warnings or "different_display_widths" in warnings:
            return block("review_model_state_and_width_before_pairing")
        try:
            experimental, result["traces"] = _ir_pair(arguments.get("project_root"), arguments["experimental_pair"])
        except (ValueError, OSError) as exc:
            reason = str(exc)
            return block(reason if re.fullmatch(r"[a-z0-9_]+", reason) else "ir_csv_unreadable")
        if result["traces"][0]["signal"] == "transmittance":
            warnings.append("transmittance_scale_unspecified_positions_only")
    if "experimental_csv" in arguments:
        if not computed or min(computed) <= 0:
            return block("positive_ir_positions_required")
        if "experimental_peaks" in arguments:
            return block("choose_one_experimental_source")
        try:
            experimental, result["trace"], samples = _ir_csv(arguments.get("project_root"), arguments["experimental_csv"])
        except (ValueError, OSError) as exc:
            reason = str(exc)
            return block(reason if re.fullmatch(r"[a-z0-9_]+", reason) else "ir_csv_unreadable")
        if not experimental:
            warnings.append("no_strict_interior_peaks")
    conversion = arguments.get("transmittance_to_absorbance")
    transmission = result.get("trace", {}).get("signal") == "transmittance"
    if conversion is not None and (not transmission or not arguments.get("overlay")
                                   or conversion not in ("fraction", "percent")):
        return block("conversion_requires_transmittance_csv_and_overlay")
    if transmission:
        trace = result["trace"]
        trace.update(extrema="minima", transmittance_unit=conversion, baseline_corrected=False)
        limit = 1 if conversion == "fraction" else 100
        if any(not 0 < y <= limit for _, y in samples):
            warnings.append("nonphysical_or_saturated_transmittance_check_raw_valleys")
            # Keep candidates elsewhere, not extrema formed by a clipped/invalid sample.
            lines = trace["csv_lines"]
            trace["excluded_valley_lines"] = [line for line in lines
                if any(not 0 < y <= limit for _, y in samples[line-3:line])]
            excluded = set(trace["excluded_valley_lines"])
            trace["csv_lines"] = [line for line in lines if line not in excluded]
            experimental = [samples[line-2][0] for line in trace["csv_lines"]]
        if not conversion:
            warnings.append("transmittance_scale_unspecified_positions_only")
    if len(computed) * len(experimental) > 1_000_000:
        return block("narrow_peak_comparison_window")
    matches = []
    for exp in experimental:
        candidates = [i for i, value in enumerate(computed) if abs(value - exp) <= tolerance]
        nearest = min(computed, key=lambda value: abs(value - exp)) if computed else None
        matches.append(dict(experimental=exp, computed=nearest, delta=None if nearest is None else nearest-exp,
                            matched=bool(candidates), candidate_indices=candidates))
    if "traces" in result:
        result["pair_review"] = _ir_shift(matches, computed)
    if any(len(r["candidate_indices"]) > 1 for r in matches):
        warnings.append("multiple_computed_candidates_within_tolerance")
    if sum(len(r["candidate_indices"]) for r in matches) > len({i for r in matches for i in r["candidate_indices"]}):
        warnings.append("computed_candidate_shared_by_experimental_peaks")
    if arguments.get("overlay"):
        try:
            if not positions or "trace" not in result:
                raise ValueError("overlay_requires_computed_ir_files_and_experimental_csv")
            result["overlay_document"] = _ir_overlay(result["trace"], samples, positions, scale, conversion)
        except ValueError as exc:
            warnings.append(str(exc) if re.fullmatch(r"[a-z0-9_]+", str(exc)) else "invalid_overlay_data")
    result.update(matches=matches, warnings=warnings, computed_positions=positions or [
        dict(raw=v, scaled=value) for v, value in zip(raw, computed, strict=True)
    ])
    return boundary(result, status="ok", side_effect_level="P0_readonly")


def boundary(payload: JsonDict, *, status: str, side_effect_level: str) -> JsonDict:
    return {
        "status": status,
        "scheduler_completed": None,
        "gaussian_normal_termination": None,
        "scientific_gate_status": "unknown",
        "publication_ready": False,
        "can_promote_to_success": False,
        "side_effect_level": side_effect_level,
        "warnings": payload.pop("warnings", []),
        "blockers": payload.pop("blockers", []),
        "input_refs": payload.pop("input_refs", []),
        "output_refs": payload.pop("output_refs", []),
        "provenance": {
            "engine": "chem-spectroscopy",
            "boundary": "spectrum processing helper only",
        },
        **payload,
    }
