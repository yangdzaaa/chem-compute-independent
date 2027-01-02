"""Existing research orchestration continuation and discovery tool adapters."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from chem_mcp_shared import JsonDict
from mcp_profiles import REGISTERED_RECIPE_IDS as REGISTERED_RECIPE_IDS
from mcp_research_context import (
    _research_blocked,
    _research_contains_redacted,
    _research_local_output_identity,
    _research_nonexecution_metadata,
    _research_persistence_error,
    _research_plan_view,
    _research_project_root,
    _research_validate_arguments_scope,
    _research_validate_step_scope,
    _revised_research_scope,
)
from mcp_research_execution import _run_persisted_research, _run_queued_research

if TYPE_CHECKING:
    from chem_compute_campaign.autonomous_models import (
        AutonomousResearchPlan,
        AutonomousResearchRequest,
        AutonomousStepResult,
        AutonomousToolStep,
    )
    from chem_compute_ops.research_plan_store import ResearchPlanStore


def chem_compute_research_orchestrate(arguments: JsonDict) -> JsonDict:
    """Capture canonical intent before the existing planner or any project operation."""
    from chem_compute_ops.research_plan_store import ResearchPlanStore, objective_card
    from project_background import current_sdk_monitor_thread

    try:
        if arguments.get("objective_update_only") is True and arguments.get("execute") is True:
            raise ValueError("research_objective_update_cannot_execute")
        root = _research_project_root(arguments)
        store = ResearchPlanStore(root)
        objective = store.capture_objective(
            arguments.get("research_question"),
            objective_ref=arguments.get("objective_ref"),
            user_goal_summary=arguments.get("user_goal_summary"),
            scope_manifest=arguments.get("scope_manifest"),
            source=arguments.get("goal_revision_source") or "user_research_question",
            session_id=current_sdk_monitor_thread(),
        )
        if arguments.get("branch_updates") or arguments.get("complete_objective"):
            objective = store.update_objective(
                objective["objective_ref"],
                branch_updates=arguments.get("branch_updates"),
                complete=arguments.get("complete_objective") is True,
            )
        if arguments.get("objective_update_only") is True:
            result: JsonDict = {"status": "saved", "objective": objective, "side_effects_executed": False}
        else:
            result = _orchestrate_captured_research({**arguments, "_objective": objective})
            if (not arguments.get("steps") and not arguments.get("recipe_id")
                    and "local_outputs" in (arguments.get("available_resources") or {})
                    and result.get("status") in {"completed", "partial_failed", "failed"}):
                from mcp_research_execution import compare_local_conformers

                # Re-bind every read, even when the plan reuses both parser receipts.
                comparison = compare_local_conformers(root, arguments, result)
                result["conformer_comparison"] = comparison
                if comparison["status"] != "complete":
                    if result["status"] == "completed":
                        result.update(status="blocked", analysis_status="completed", blockers=comparison["blockers"])
                    result["next_action"] = comparison.get("next_action") or (
                        "仅保留已解析的单项结果。核对 conformer_comparison.blockers 和原始输出后"
                        "再比较,不要重投计算。"
                    )
        # A refresh failure after dispatch cannot turn a real receipt into a
        # no-execution block or discard the token needed for reconciliation.
        result["objective_ref"] = objective["objective_ref"]
        try:
            refreshed = store.read_objective(objective["objective_ref"])
            if refreshed is None:
                raise ValueError("research_objective_missing")
            result["objective_context"] = objective_card(refreshed, project_root=store.project_root)
        except (ValueError, OSError, TypeError, KeyError):
            result.setdefault("warnings", []).append("research_objective_refresh_failed")
            return result
        # This is a rebuildable projection, not execution authority.
        try:
            from chem_compute_ops.project_layout import update_overview

            update_overview({"project_root": str(store.project_root)})
        except (ValueError, OSError, KeyError, TypeError):
            result.setdefault("warnings", []).append("research_overview_projection_pending")
        return result
    except (ValueError, OSError, TypeError) as exc:
        return {**_research_blocked(str(exc)), "plan_persistence": _research_persistence_error(exc)}


def _gas_workload_handoff(scope: JsonDict, engine: str | None, *, inventory: bool = False) -> JsonDict | None:
    """Combine the original Opt selection and gas review receipts, not a new solvent model."""
    params = scope.get("parameters")
    reviews = scope.get("optimization_review")
    sources = scope.get("sources")
    controls = {"route", "nprocshared", "memory"} if engine == "gaussian" else {"keywords", "nprocs", "maxcore_mb"}
    if (engine not in {"gaussian", "orca"} or not isinstance(params, dict)
            or not isinstance(reviews, dict) or set(reviews) != {engine}
            or not isinstance(sources, list) or not sources
            or not all(isinstance(row, dict) and row.get("engine") == engine and row.get("candidate_id")
                       for row in sources)
            or not isinstance(params.get("selection"), dict)
            or not controls | {"smiles", "charge", "multiplicity", "rmsd_angstrom"} <= params.keys()
            or params.keys() - controls - {"selection", "smiles", "charge", "multiplicity", "rmsd_angstrom",
                                          "review_only", "atom_maps", "degeneracies", "symmetry_aware",
                                          "expected_sha256", "skip_invalid_frames", "screening_energy_unit"}
            or not isinstance(scope.get("output_stem"), str) or not scope["output_stem"]
            or set(scope) - {"project_root", "workspace_root", "backend", "source_path", "output_stem",
                             "parameters", "engine", "sources", "optimization_review", "child_review"}):
        return None
    gas = reviews[engine]
    if not isinstance(gas, dict) or not isinstance(gas.get("geometry_review"), dict):
        return None
    policy: JsonDict = {"sources": sources}
    for key, value in gas.items():
        if (key in {"electronic_model", "single_point_model", "geometry_review", "spin_tolerance"}
                or (inventory and key == "temperature_k" and "child_review" in scope)):
            policy[key] = value
        elif key not in params or params[key] != value:
            return None
    for key in ("electronic_model", "single_point_model"):
        if key == "single_point_model" and key not in gas:
            continue
        if not isinstance(gas.get(key), dict) or gas[key].get("environment") != "gas":
            return None
    if "child_review" in scope:
        policy["child_review"] = scope["child_review"]
    return {
        "server": "visualization", "tool": "visualization_molecular_analysis",
        **({"inventory_only": True, "comparison_performed": False} if inventory else {}),
        "workload_request": {
            "operation": "conformer_inputs", "engine": engine, "source_path": scope["source_path"],
            "output_stem": scope["output_stem"], "parameters": {**params, "review_only": True, "workload_review": policy},
        },
        "next_action": (
            "执行只读 workload_request,按 candidate_id、role 核对 child_inventory 和 unverified_representative_jobs。"
            "未提供 child_review 时不能抵扣频率和单点。additional_job_upper_bounds 是上界,不是提交清单。"
            "先查完整日志与在途任务;单点不能代替频率,改变温度另查热修正。不提交。"
            if inventory else
            "先执行 workload_request,核对原气相代表和子任务回执。气相缺口不是水中作业数。"
            "若求水中极小值与自由能,原末帧只作初猜;按确认的水溶剂模型分别复核优化、频率和所需单点,"
            "不可沿用气相电子能或热校正。仅在明确接受固定气相几何近似时,才用 "
            "single_point_approximation=solvent_on_gas_geometry 复核水中单点,不能当溶液自由能。"
            "不提交,缺日志先查在途任务。"
        ),
    }


def _read_solvent_receipt(files, path):
    if not isinstance(path, str) or not path.lower().endswith((".log", ".out", ".txt")):
        raise ValueError("local_solvent_log_required")
    try:
        with files.open_binary(path) as stream:
            if path.lower().endswith(".txt"):
                if not re.match(rb"PySCF version [\w.+-]+\r?\n", stream.read(128)):
                    raise ValueError("pyscf_text_log_required")
                stream.seek(0)
            raw = stream.read(16 * 1024 * 1024 + 1)
    except (ValueError, OSError) as exc:
        raise ValueError("local_solvent_log_unreadable") from exc
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("solvent_log_size_limit")
    return raw, hashlib.sha256(raw).hexdigest()


def _pyscf_reported_conditions(
    raw: bytes, *, include_symmetry: bool = False, modes: bool = False, energies: bool = False,
) -> JsonDict:
    """Inventory only, never a fragment, success receipt or proof of a gas phase."""
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    result: JsonDict = {"environment": None}
    if len(re.findall(r"^PySCF version ", text, re.M)) != 1:
        return {**result, "reason": "pyscf_single_record_required"}
    for key, prefix, pattern, convert in (
        ("charge", "[INPUT] charge = ", r"([+-]?\d{1,6})", int),
        ("spin", "[INPUT] spin (= nelec alpha-beta = 2S) = ", r"([+-]?\d{1,6})", int),
        ("temperature_k", "temperature ", r"(\d{1,8}(?:\.\d+)?) \[K\]", float),
        ("pressure_pa", "pressure ", r"(\d{1,14}(?:\.\d+)?) \[Pa\]", float),
        ("method", "method = ", r"([a-zA-Z0-9_-]{1,32})", str),
        ("basis", "basis = ", r"([a-zA-Z0-9_+*(),.-]{1,64})", str),
    ):
        rows = re.findall("^" + re.escape(prefix) + r"(.*)$", text, re.M)
        match = re.fullmatch(pattern, rows[0]) if len(rows) == 1 else None
        result[key] = convert(match[1]) if match else None
    if energies:
        result["exit_code"] = None
        try:
            from chem_compute_campaign.pyscf_ensemble import gas_frequency_record

            record = gas_frequency_record(raw, result)
        except ImportError:
            record = {"reason": "pyscf_analysis_dependencies_missing"}
        if "reason" in record:
            result["energy_review_issue"] = record["reason"]
        else:
            result.update(printed_electronic_hartree=record["point"]["energy_hartree"],
                          printed_g_hartree=record["thermal"]["freeenergy"])
    if modes:
        try:
            from chem_compute_campaign.pyscf_ensemble import printed_mode_inventory

            result["raw_cm1"] = printed_mode_inventory(raw)
        except (ImportError, ValueError, OverflowError):
            result["reason"] = "review_original_pyscf_mode_table"
    if include_symmetry:
        values = re.findall(r"^Symmetry number (.*)$", text, re.M)
        result["rotational_symmetry_number"] = (
            int(values[0]) if len(values) == 1 and re.fullmatch(r"[1-9]\d{0,5}", values[0]) else None
        )
    return result


def _raw_ir_window(question, *, ir_receipt=False):
    """Offer a search bin for one raw wavenumber, never a shift or experimental match."""
    if ((not ir_receipt and not re.search(r"红外|\b(?:infrared|ir)\b", question))
            or re.search(r"实验|实测|缩放|校正|同位素|拉曼|容差|误差|\b(?:measured|experimental|scaled|raman)\b", question)):
        return None
    text = re.sub(r"cm\s*(?:⁻¹|\^?[-\u2212]1)", "", question)
    match = re.fullmatch(
        r"[^0-9±.+\u2212-]*(\d{2,5})(?:\s*±\s*(\d{1,4}(?:\.\d+)?))?\s*附近[^0-9±.+\u2212-]*", text,
    )
    if not match:
        return None
    center = int(match[1])
    half_width = float(match[2]) if match[2] else .5
    if not 0 < half_width < center:
        return None
    return [center - half_width, center + half_width]


def _peak_receipt_handoff(raw, routes, conditions, label, infrared, window):
    """Do not infer a channel, peak identity or a dipole deficit from printed modes."""
    try:
        from chem_compute_campaign.pyscf_ensemble import gas_frequency_record

        record = gas_frequency_record(raw, conditions[label])
    except ImportError:
        record = {"reason": "pyscf_analysis_dependencies_missing"}
    handoff = dict(independent_sources=routes, reported_conditions=conditions,
                   spectrum_kind_confirmed=infrared, intensities_verified=False, missing_single_points=None)
    if "reason" in record:
        return dict(**handoff, reason=record["reason"], next_action="先核实原始几何、完整频率与方法,不推断缺几个偶极点。")
    conditions[label]["raw_cm1"] = record["modes"]
    if not infrared:
        return dict(**handoff, next_action="已读取振动波数。先核实光谱类型和目标峰,不能凭波数认定红外强度或补算数。")
    name = Path(routes[label]["path"]).name
    return dict(
        **handoff, skill_script="chem-real-compute-orchestration/scripts/ir_from_dipoles.py",
        inventory_template=dict(
            model=dict(**record["model"], charge=record["fragment"]["charge"], spin=0),
            frequency_source=dict(path=name, fragment=record["fragment"], raw_cm1=record["modes"]),
            sha256={name: routes[label]["expected_sha256"]},
            **({"plan_dipoles": {"window_cm1": window}} if window else {}),
        ),
        next_action=(
            "打印位移不足以计数。核实气相末帧与目标模式,备齐同源全精度 log (末帧 JSON)、hessian、directions 和摘要。"
            "给 inventory_template 补这些文件及 plan_dipoles.inventory (原始偶极回执列表)、steps_bohr_sqrt_u (两档步长)。"
            "仅核对目标模式,不按全谱总数补算。"
            + ("保留并复核 window_cm1 (未指定容差时暂按整数波数 ±0.5 分箱,不是实验容差)。"
               "多候选先看位移。唯一候选时按 missing 中带符号的 Bohr 几何和原模型准备缺失偶极,不直接执行。"
               if window else "先核实未缩放波数范围,补 plan_dipoles.window_cm1 再查目标峰。")
            + "唯一且齐全时将 replay_request 原样交回同一脚本复核积分强度,需要展宽才加 fwhm。不凭峰序归属。"
        ),
    )


def _stretch_graph_check(question: str, smiles: str, targets: list[tuple[str, str]]) -> JsonDict:
    """Check explicit graph properties only; no name resolution or spectral assignment."""
    from collections import Counter

    from servers.rdkit_molecules import load_molecule

    check: JsonDict = {"smiles": smiles, "chemical_name_verified": False, "issues": []}
    try:
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        mol = load_molecule({"smiles": smiles})
    except ImportError:
        return {**check, "issues": ["rdkit_graph_check_unavailable"]}
    except (ValueError, RuntimeError):
        return {**check, "issues": ["invalid_smiles"]}
    check["graph_formula"] = CalcMolFormula(mol)
    # Only compare a labelled, plain molecular formula. Do not infer one from a name.
    declared = re.findall(
        r"分子式\s*(?:[:\uff1a=为是]\s*)?((?:[A-Z][a-z]?[0-9]{0,3})+)(?=$|[\s,\uff0c\u3002;\uff1b?\uff1f])", question,
    )
    check["declared_formula"] = declared[0] if len(declared) == 1 else None
    if len(declared) == 1:
        counts = Counter()
        for symbol, n in re.findall(r"([A-Z][a-z]?)([0-9]*)", declared[0]):
            counts[symbol] += int(n or 1)
        if counts != Counter(atom.GetSymbol() for atom in mol.GetAtoms()):
            check["issues"].append("formula_mismatch")
    check["index_basis"] = "zero_based_rdkit_add_hs_before_embedding"
    check["target_bonds"] = []
    for a, b in targets:
        pairs = []
        for bond in mol.GetBonds():
            x, y = bond.GetBeginAtom(), bond.GetEndAtom()
            if (x.GetSymbol(), y.GetSymbol()) == (b, a):
                x, y = y, x
            if (x.GetSymbol(), y.GetSymbol()) == (a, b):
                pairs.append([x.GetIdx(), y.GetIdx()])
        check["target_bonds"].append({"elements": [a, b], "atom_pairs": pairs})
        if not pairs:
            check["issues"].append("target_bond_absent")
    return check


def _conformer_search_preview(question: str, scope: JsonDict, *, minimum: bool, ensemble_ir: bool) -> JsonDict | None:
    """Pass one explicit, case-sensitive SMILES as data to the existing RDKit validator."""
    from chem_compute_campaign.research_goal_classification import _stretch_targets

    stretch = _stretch_targets(question) if minimum else []
    if (set(scope) - {"project_root", "workspace_root", "backend", "smiles"}
            or scope.get("backend", "local") != "local"
            or re.search(r"不要|禁止|不许|不做|不使用|\b(?:never|without|avoid|do not)\b", question, re.I)):
        return None
    labels = list(re.finditer(r"(?i:smiles)\s*(?:[:=\uff1a]|是|为|\bis\b)\s*", question))
    smiles = scope.get("smiles")
    if labels:
        value = question[labels[0].end():]
        if len(labels) != 1:
            return None
        token = re.match(r"([^\s,;\uff0c\u3002\uff1b\uff1f?]+)(?:\s*[,;\uff0c\u3002\uff1b\uff1f?]|\s*$)", value)
        if not token:
            # Whitespace plus Chinese IR prose, not a second molecule or an
            # unparsed parameter. Preserve the original case-sensitive token.
            token = re.fullmatch(r"(\S+)[ \t]+([一-鿿].*)", value)
            if not minimum or not token:
                return None
            prose = re.sub(r"(?<![A-Za-z])(?:[CHONSPF][-\u2010-\u2014\u2212][CHONSPF]|IR)(?![A-Za-z])",
                           "", token[2])
            if (not (stretch or re.search(r"红外|(?<![a-z])ir(?![a-z])", token[2], re.I))
                    or not re.fullmatch(r"[一-鿿 ,;\uff0c\u3002\uff1b\uff1f?]+", prose)
                    or re.search(r"^(?:和|与|及|还有)|溶剂|溶液|温度|压力|电荷|自旋|多重度|基组|约束", prose)):
                return None
        if "smiles" in scope and smiles != token[1]:
            return None
        smiles = token[1]
    if not isinstance(smiles, str) or not re.fullmatch(r"[A-Za-z0-9@+%#=:/\\()\[\]*-]{1,512}", smiles):
        return None
    graph = _stretch_graph_check(question, smiles, stretch) if stretch else None
    if graph and graph["issues"]:
        return {"graph_check": graph, "next_action": (
            "目标结构核对未通过: " + ", ".join(graph["issues"]) +
            "。核实分子图、分子式及目标键后再筛选;不能据当前输入报告该伸缩峰。"
        )}
    validation = (
        "核实环境、方法和授权后可用 local_run_python_env。先检查电子与几何收敛、末步梯度,"
        "仅在同级同态优化末帧求 Hessian,留存初末坐标、质量与日志。投影平移转动后核对模式数与虚频,"
        "只判局部极小值。无强度时只报谐频,spectroscopy_broaden_ir 等高预览不代表可见红外峰。"
    )
    followup = (validation if minimum else
                "确认环境、方法与授权后才做单点。力场排序和固定几何电子能都不证明量化极小值、自由能或布居。")
    reuse = ""
    infrared = re.search(r"红外|(?<![a-z0-9_])(?:infrared|ir)(?![a-z0-9_])", question, re.I)
    if minimum and (stretch or infrared):
        reuse = "先查项目中同物种、同构象、同级同态的优化与频率回执,能复用则跳过筛选及已完成计算。"
        if stretch:
            followup += (
                "图核对不验证化学名;未明确给出普通分子式时未核对组成。单构象参考不代表常温谱;逐个优化代表帧。"
                "核实目标键和原子映射,按末帧各模式沿键的相对位移筛查,不按频率排序猜归属。"
                "有两套可比模式可用 spectroscopy_broaden_ir 的 stretch_comparison 核对。"
                "仅需位置时报告构象和方法下的未缩放谐频参考,非实验值,不必补算偶极。"
            )
        if infrared:
            followup += ("按末帧键和方向核对模式。已有 PySCF 模式时按 Skill ir_from_dipoles.py "
                         "的 plan_dipoles 对账正负位移,只补缺失的偶极,不把一支模式当完整谱。")
    if ensemble_ir:
        followup = (
            "力场排序与采样次数都不是布居。逐个代表做优化与频率验证。" + validation
            + "按优化末帧重新去重,核实物理简并度、同一方法、介质、温度和标准态,有可比自由能后才用 "
            "reaction_free_energies 的 ensemble_only 复核 weight。按同一极小值绑定频率、振动方向和偶极导数或红外强度。"
            "逐个给 ir_template 补 peaks(每项 frequency 为原始 cm⁻¹,intensity 为同单位峰高),统一展宽,勿逐谱归一。"
            "对照模式位移与布居加权贡献,不能凭最强峰判定最常见构象。"
        )
    sample = not minimum or (stretch and re.search(r"常温|室温|room temperature", question, re.I))
    return {
        **({"graph_check": graph} if graph else {}),
        **({"population_inferred": False, "ir_peaks_available": False, "ir_template": {
            "server": "spectroscopy", "tool": "spectroscopy_broaden_ir", "arguments": {"fwhm": 20},
        }} if ensemble_ir else {}),
        "search_template": {"server": "structure", "tool": "structure_conformer_search",
                            "arguments": {"smiles": smiles, "num_conformers": 20 if sample else 1, "write_converged_sdf": True}},
        "candidate_preview": {"server": "visualization", "tool": "visualization_molecular_analysis",
                              "arguments": {"operation": "conformer_inputs"}},
        "next_action": (
            reuse + "先核实单分子 SMILES、立体化学及质子化态。获准写文件后给 search_template 补项目计算目录下"
            "未占用的绝对 .sdf output_path;仅为小分子初筛,按柔性与预算调整。"
            "成功后以 output_receipt.project_relative_path 为 source_path,复制 candidate_preview_parameters "
            "到 candidate_preview 的 parameters,核实 multiplicity 并选 rmsd_angstrom、symmetry_aware。"
            "指定支持的 engine 后只读复核 selection.frame_indices。可选本地 pyscf 取得代表帧 pyscf_start,"
            + followup
        ),
    }


def _conformer_order_preview(scope: JsonDict) -> JsonDict | None:
    """Recover the screened representatives; do not substitute another search or infer quantum results."""
    path, params = scope.get("source_path"), scope.get("parameters", {})
    if (scope.keys() - {"project_root", "workspace_root", "backend", "source_path", "parameters", "engine"}
            or scope.get("backend", "local") != "local" or scope.get("engine") not in (None, "pyscf", "gaussian", "orca")
            or not isinstance(path, str) or Path(path).suffix.lower() != ".sdf"
            or Path(path).is_absolute() or ".." in Path(path).parts
            or not isinstance(params, dict) or params.get("review_only", True) is not True
            or params.keys() - {"smiles", "charge", "multiplicity", "rmsd_angstrom", "symmetry_aware",
                                "atom_maps", "expected_sha256", "review_only", "preview_scene"}):
        return None
    args = {"operation": "conformer_inputs", "source_path": path,
            "parameters": {"review_only": True, "preview_scene": {}, **params}}
    if scope.get("engine"):
        args["engine"] = scope["engine"]
    return {
        "candidate_preview": {"server": "visualization", "tool": "visualization_molecular_analysis",
                              "arguments": args},
        "comparison_performed": False,
        "next_action": (
            "取原筛选 SDF、candidate_preview_parameters 和原量化引擎,沿用已核实的电荷、多重度、"
            "rmsd_angstrom 与对称设置,核对 expected_sha256 后只读调用 candidate_preview。"
            "按 scene.source.frame_sources 的 frame_index、candidate_id、原子映射和几何匹配原输入与输出,"
            "可用 preview_scene.coordinate 复核二面角。初筛看 sd_record.declared_rdkit_screening,"
            "量化核实同一电子态、方法、基组、介质、收敛与单位后,两列各自减同一参考帧。"
            "只有摘要时标为未核实,不凭排序或帧号认领结果。固定几何单点与力场都不能证明极小值或布居。"
            "预算有限先保留两种排序各自偏好的不同代表,同级优化后去重,对保留结构做频率并统一热化学条件。"
        ),
    }


def _orca_sp_from_gaussian(stream, path, engine):
    """Review only: match the native optimized endpoint to the frame import will expose."""
    stream.seek(0)
    raw = stream.read(16 * 1024 * 1024 + 1)
    if engine != "gaussian" and not (
        engine is None and b"Standard orientation:" in raw and b"SCF Done:" in raw
    ):
        return None
    if len(raw) > 16 * 1024 * 1024:
        return None
    source = dict(engine="gaussian", path=path, sha256=hashlib.sha256(raw).hexdigest())
    result = dict(server="visualization", tool="visualization_molecular_analysis",
                  independent_sources={"optimization": source}, target_engine="orca",
                  followup_kind="single_point", execution_performed=False)
    try:
        from chem_compute_gaussian.scientific_reader import read_scientific, segment_boundaries
    except ImportError:
        return dict(result, reason="gaussian_reader_unavailable",
                    next_action="在具备 Gaussian 输出解析依赖的环境回读旧日志,无需重算优化。")
    try:
        if len(segment_boundaries(raw.decode("utf-8", errors="replace"))[0]) != 1:
            return dict(result, reason="select_gaussian_optimization_segment",
                        next_action="多段日志先核实目标优化作业的段号和终止情况,不可默认使用最后一段。")
        record = read_scientific(path, raw, irc_role="optimization")
        data = read_scientific(path, raw)["data"]
        numbers, final = record["frames"][-1]
        if (data["atomnos"] != numbers or data["atomcoords"][-1] != final or not numbers
                or record.get("energy_scope", "molecular") != "molecular"):
            raise ValueError("verify_printed_optimization_endpoint")
    except (ValueError, IndexError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        reason = str(exc)
        return dict(result, reason=reason if re.fullmatch("[a-z0-9_]+", reason) else "verify_gaussian_optimization",
                    summary_request=dict(operation="output_summaries", parameters=dict(
                        sources=[dict(engine="gaussian", path=path, level="SCF", include_evidence=True)])),
                    next_action="先用 summary_request 诊断终止、优化收敛、段号和几何。不能认定末帧已优化或准备新单点。")
    source.update(segment_index=0, frame_index=len(data["atomcoords"])-1, atomnos=numbers,
                  unit="angstrom", charge=record["state"][0], multiplicity=record["state"][1])
    return dict(result,
        import_request=dict(operation="import", engine="gaussian", source_path=path),
        export_template=dict(operation="export_data", format="xyz", parameters=dict(
            frame_index=source["frame_index"], optimization_candidate=dict(
                charge=source["charge"], multiplicity=source["multiplicity"]))),
        next_action=(
            "先用 import_request 回读,核对 source.sha256 和段号。沿用末帧原子顺序、Å、电荷及多重度。"
            "独立核实分子图、映射与容差,将 smiles、rmsd_angstrom 和必要的 atom_map 填入 optimization_candidate。"
            "经允许后用 export_template 加 document 和新 .extxyz 输出路径,确认 matches_printed_final 与 "
            "matches_imported_frame 均为真。给 candidate_preview_template 补 engine=orca,先 review_only。"
            "另核目标方法、基组、介质和资源,用已核 selection 只准备 SP NoAutoStart,不沿用轨道或重做优化。"
            "核查新输入用 chem_compute_project_prepare(execute=false)。未执行 ORCA,旧优化能不是新单点结果。"
        ))


def _ir_input_role(raw, role, mode):
    """The mode receipt binds an unordered set of digests, not the roles of its files."""
    import io
    import math

    try:
        if role == "optimized":
            record = json.loads(raw.splitlines()[-1])
            return (isinstance(record, dict) and isinstance(record.get("initial"), dict)
                    and isinstance(record.get("final"), dict)
                    and isinstance(record.get("frequencies_cm1"), list)
                    and len(record["frequencies_cm1"]) == mode["total_modes"])
        # Inspect only the bounded header; do not load an array or unpickle data.
        from numpy.lib import format as npy

        stream = io.BytesIO(raw)
        reader = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}
        shape, _, dtype = reader[npy.read_magic(stream)](stream)
        if (dtype.kind not in "fiu" or stream.tell() + dtype.itemsize * math.prod(shape) != len(raw)
                or any(n <= 0 for n in shape)):
            return False
        if role == "directions":
            return len(shape) == 3 and shape[0] == mode["total_modes"] and shape[2] == 3
        return len(shape) == 4 and shape[0] == shape[1] and shape[2:] == (3, 3)
    except (ValueError, KeyError, IndexError, TypeError, OSError, RecursionError, EOFError, OverflowError):
        return False


def _ir_coverage_sources(root, sources, mode):
    from servers.spectroscopy import _ir_bytes

    record = None
    pins = {"single": mode}
    missing = []
    if "source" in sources:
        source = sources["source"]
        extension = Path(source).suffix.lower().lstrip(".")
        if extension not in {"xyz", "extxyz", "sdf"}:
            raise ValueError("invalid_source_extension")
        try:
            raw = _ir_bytes(root, source, extension)
        except (ValueError, OSError):
            missing.append("source_unreadable")
        else:
            pins["source"] = dict(path=source, sha256=hashlib.sha256(raw).hexdigest())
    else:
        missing.append("source")
    for role in ("optimized", "directions", "hessian"):
        if role not in sources:
            missing.append(role)
            continue
        try:
            raw = _ir_bytes(root, sources[role], "json" if role == "optimized" else "npy")
        except (ValueError, OSError):
            missing.append(role + "_unreadable")
            continue
        digest = hashlib.sha256(raw).hexdigest()
        pins[role] = dict(path=sources[role], sha256=digest)
        if digest not in mode["input_digests"]:
            missing.append(role + "_digest_mismatch")
        elif not _ir_input_role(raw, role, mode):
            missing.append(role + "_role_mismatch")
        elif role == "optimized":
            record = json.loads(raw.splitlines()[-1])
    if len({item["sha256"] for item in pins.values()}) != len(pins):
        missing.append("distinct_sources_required")
    return pins, missing, record


def _ir_coverage_preview(scope, sources, question):
    """Inspect one selected line, not a population or a job-completion receipt."""
    from servers.spectroscopy import _ir_mode

    frame_review = "帧" in question and re.search(r"镜像|重复", question) and re.search(r"待补|缺档|核实", question)
    if (not re.search(r"候选|构象", question)
            or not (frame_review or ("谱" in question and re.search(r"算完|补算|补哪|还缺|代表整体|所有分子", question)))
            or re.search(r"机器学习|训练|预测|泛化|拉曼|质谱|核磁|衍射|远程|集群|禁止|不许|不得|"
                         r"别读|勿读|不要读|不读|不看|不打开|\b(?:ml|mlip|raman|nmr)\b", question)
            or scope.keys() - {"project_root", "workspace_root", "backend", "engine", "local_outputs"}
            or scope.get("backend", "local") != "local" or scope.get("engine", "pyscf") != "pyscf"
            or "single" not in sources or sources.keys() - {"single", "optimized", "directions", "hessian", "source"}
            or not all(isinstance(path, str) and path for path in sources.values())):
        return None
    root = scope["project_root"]
    try:
        mode = _ir_mode(root, sources["single"], allow_area_only=True)
        pins, missing, _ = _ir_coverage_sources(root, sources, mode)
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError):
        return None
    candidate_args = dict(operation="conformer_inputs", engine="pyscf", parameters=dict(review_only=True))
    if "source" in pins:
        candidate_args["source_path"] = sources["source"]
    if not missing:
        candidate_args["parameters"].update(
            expected_sha256=pins["source"]["sha256"],
            ir_coverage_review={k: dict(path=v["path"], sha256=v["sha256"]) for k, v in pins.items()},
        )
    return dict(
        independent_sources=pins, ir_coverage_review=True, missing=missing,
        completed_candidates=None, population_inferred=False, full_spectrum=False,
        candidate_template=dict(server="visualization", tool="visualization_molecular_analysis",
                                arguments=candidate_args),
        next_action=(
            "一支未加权红外峰不代表完整谱或全部构象。先核对 missing 与原件角色;摘要命中不证明任务完成。"
            "核对 candidate_template 的原候选 source_path 与摘要,补 project_root 和已核实的分子图、电荷、自旋及去重参数。"
            "保留 ir_coverage_review 自动核对原 candidate_id 与初始坐标。另查几何来源摘要、退出回执、优化末态、"
            "方法和完整实频。缺档先找记录,不把未核实当未计算。duplicate_of 不加权,镜像需另核环境与末态。"
            "若有 mirror_preview_scene,在同一候选源上去掉 ir_coverage_review,用它作 preview_scene 核对原帧对。"
            "同一构象用 ir_from_dipoles.py 的 plan_dipoles.inventory 核原偶极并只列缺项。"
            "仅两支独立构象且有同温自由能和简并度依据时,才用 spectroscopy_broaden_ir 的 "
            "equilibrium_scenario 复核条件权重;不能默认等权。"
        ),
    )


def _isotope_stretch_preview(scope, sources, question):
    """Pin named Skill inputs only. A geometry-derived site still needs review."""
    import math

    from servers.spectroscopy import _ir_bytes, _ir_mode

    exchange = re.search(
        r"(?<![a-z0-9_])([chonspf]|cl|br)\s*[-\u2010-\u2014\u2212]\s*h\s*(?:换[成为]?|改为|→|->)\s*"
        r"\1\s*[-\u2010-\u2014\u2212]\s*d(?![a-z0-9_])", question,
    )
    hydroxyl = re.search(r"羟基[一-鿿 ]{0,4}?(?:h|氢)\s*(?:换[成为]?|改为|→|->)\s*(?:d|氘)", question)
    if (not (exchange or hydroxyl) or not re.search(r"hessian|之前|已有|旧|复用", question)
            or scope.keys() - {"project_root", "workspace_root", "backend", "engine", "local_outputs"}
            or scope.get("backend", "local") != "local" or scope.get("engine", "pyscf") != "pyscf"
            or not sources or sources.keys() - {"optimized", "hessian", "directions", "single"}
            or re.search(r"溶剂|水中|水里|水相|溶液|介质|模型|基组|泛函|方法|约束|速率|势垒|"
                         r"远程|集群|禁止|不许|不得|别读|勿读|不要读|不读|不看|不要看|不打开", question)):
        return None
    # Never discard a second model, isotope site or unknown identifier.
    site = exchange or hydroxyl
    remainder = question[:site.start()] + question[site.end():]
    if re.search(r"[a-z0-9_]", re.sub(r"(?<![a-z0-9_])(?:pyscf|hessian)(?![a-z0-9_])", "", remainder)):
        return None
    if not all(isinstance(p, str) and p and Path(p).as_posix() == p and not Path(p).is_absolute()
               and ".." not in Path(p).parts and "\\" not in p for p in sources.values()):
        return None
    root = scope["project_root"]
    missing, pins = [], {}
    preview = dict(
        isotope_skill="chem-real-compute-orchestration/scripts/ir_from_dipoles.py",
        independent_sources=pins, missing=missing, executed=False, isotope_intensities_available=False,
        requires_review=["same_model_and_medium", "unconstrained_minimum", "atom_mapping_and_mass",
                         "replay_original_modes"],
        next_action=(
            "仅核对指定原件。按 missing 补优化末帧记录 optimized、原始 hessian 和全精度 directions,不从峰表推算。"
            "候选键来自末帧几何推断。replay_template 只供复核,不表示已验证 Hessian 或振动模式。"
            "核实同一无约束极小值、模型和介质不变、原子顺序和零基换质量位点后,才可确认 unconstrained=true。"
            "在项目根目录按 isotope_skill 的 isotope_stretch 复验原频率与方向,重投影平动转动并检查模式混合。"
            "只比较未缩放谐频,不沿用旧强度;改变方法或介质需另核 Hessian。"
        ),
    )
    for role in ("optimized", "hessian", "directions"):
        if role not in sources:
            missing.append(role)
            continue
        try:
            path = sources[role]
            raw = _ir_bytes(root, path, "json" if role == "optimized" else "npy")
            pins[role] = dict(path=path, expected_sha256=hashlib.sha256(raw).hexdigest())
            if role == "optimized":
                record = json.loads(raw.splitlines()[-1])
            elif not raw.startswith(b"\x93NUMPY"):
                missing.append(role + "_npy_required")
        except (ValueError, OSError, IndexError, RecursionError):
            missing.append(role + "_unreadable")
    if missing:
        return preview
    hashes = {pin["path"]: pin["expected_sha256"] for pin in pins.values()}
    if len(hashes) != len(pins):
        missing.append("distinct_sources_required")
        return preview
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds

        state = record["final"]
        model = dict(method=record["method"], basis=record["basis"], charge=state["charge"], spin=state["spin"])
        atoms = state["atom"]
        initial = record["initial"]
        if (not 2 <= len(atoms) <= 256 or state["unit"] != "Angstrom" or record["converged"] is not True
                or any(initial[k] != state[k] for k in ("unit", "charge", "spin"))
                or [a[0] for a in initial["atom"]] != [a[0] for a in atoms]
                or not all(type(m) in (float, int) and math.isfinite(m) and m > 0 for m in record["masses"])
                or len(record["masses"]) != len(atoms) or not record["frequencies_cm1"]
                or not all(isinstance(model[k], str) and 0 < len(model[k]) <= 128 for k in ("method", "basis"))
                or any(type(model[k]) is not int for k in ("spin", "charge"))):
            raise ValueError
        if "single" in sources:
            line = _ir_mode(root, sources["single"], allow_area_only=True)
            pins["single"] = dict(path=line["path"], expected_sha256=line["sha256"])
            if (line["model"] != model or not set(hashes.values()) <= set(line["input_digests"])
                    or line["total_modes"] != len(record["frequencies_cm1"])
                    or not math.isclose(line["raw"], record["frequencies_cm1"][line["mode_1based"]-1], abs_tol=1e-4)):
                missing.append("matching_mode_receipt_required")
                return preview
        mol = Chem.RWMol()
        conf = Chem.Conformer(len(atoms))
        for symbol, xyz in atoms:
            if (not isinstance(symbol, str) or not re.fullmatch("[A-Z][a-z]?", symbol) or len(xyz) != 3
                    or not all(type(v) in (float, int) and math.isfinite(v) for v in xyz)):
                raise ValueError
            conf.SetAtomPosition(mol.AddAtom(Chem.Atom(symbol)), xyz)
        mol.AddConformer(conf)
        rdDetermineBonds.DetermineConnectivity(mol)
        element = exchange[1].capitalize() if exchange else "O"
        pairs = [[a.GetIdx(), b.GetIdx()] for a in mol.GetAtoms() if a.GetSymbol() == element
                 for b in a.GetNeighbors() if b.GetSymbol() == "H"]
        preview["candidate_bonds_zero_based"] = pairs
        if len(pairs) != 1:
            missing.append("unique_hydrogen_site_required")
            return preview
        index = pairs[0][1]
        preview["source_mass_u"] = record["masses"][index]
        if round(preview["source_mass_u"]) != 1:
            missing.append("verify_protium_source_mass")
            return preview
        preview["mass_source"] = "RDKit GetMassForIsotope(1,2)"
        preview["replay_template"] = dict(
            log=sources["optimized"], hessian=sources["hessian"], directions=sources["directions"],
            model=model, sha256=hashes, isotope_stretch=dict(
                bond=pairs[0], atom_index=index, target_mass_u=Chem.GetPeriodicTable().GetMassForIsotope(1, 2),
                unconstrained=None,
            ),
        )
    except ImportError:
        missing.append("rdkit_required_for_site_review")
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, OSError, OverflowError):
        missing.append("check_final_geometry_model_masses_and_mode_receipt")
    return preview


def _archived_media_review(scope, sources):
    """Resolve only explicit project files or direct children, never a recursive job search."""
    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore

    if (scope.keys() - {"project_root", "workspace_root", "backend", "local_outputs", "engine"}
            or scope.get("backend", "local") != "local" or scope.get("engine", "pyscf") != "pyscf"
            or not 1 <= len(sources) <= 4):
        return None
    app = ProjectApplication(scope["project_root"])
    files = ProjectFileStore(app.project_root, app.authority_context["evidence_root"],
                             durable_store=app.durable_store, protection_snapshot=app.protection_snapshot)
    paths = []
    try:
        for path in sources.values():
            if not isinstance(path, str) or not Path(path).parts or Path(path).is_absolute() or ".." in Path(path).parts:
                return None
            if path.lower().endswith((".log", ".out", ".txt")):
                paths.append(path)
            else:
                children = [item["path"] for item in files.list(path)
                            if item["type"] == "file" and item["path"].lower().endswith((".log", ".out", ".txt"))]
                if not children or len(children) > 32:
                    return None
                for child in sorted(children):
                    if child.lower().endswith(".txt"):
                        with files.open_binary(child) as stream:
                            if not re.match(rb"PySCF version [\w.+-]+\r?\n", stream.read(128)):
                                continue
                    paths.append(child)
        if len(paths) not in (3, 4) or len(set(map(Path, paths))) != len(paths):
            return None
        pins, frames, conditions = {}, [], {}
        for i, path in enumerate(paths):
            raw, digest = _read_solvent_receipt(files, path)
            info = _pyscf_reported_conditions(raw)
            if info.get("method") not in ("RHF", "ddCOSMORHF"):
                return None
            if info["method"] == "ddCOSMORHF":
                eps = re.findall(rb"^eps = ([0-9.]+)\r?$", raw, re.M)
                info["printed_epsilon"] = eps[0].decode() if len(eps) == 1 else None
            key = f"log{i}"
            pins[key] = dict(path=path, expected_sha256=digest)
            conditions[key] = info
            if info["method"] == "RHF":
                frames.append(pins[key])
    except (ValueError, OSError):
        return None
    if len(frames) != 2:
        return None
    result = dict(independent_sources=pins, reported_conditions=conditions, comparison_performed=False,
                  fixed_geometry_inventory=True,
                  population_inferred=False, next_action="先核对各份输出的电荷、自旋和基组,不能混用不同条件。")
    charges = {info["charge"] for info in conditions.values()}
    if (len(charges) != 1
            or len({info["basis"] for info in conditions.values()}) != 1
            or any(info["spin"] != 0 or info["charge"] is None or not info["basis"] for info in conditions.values())):
        return result
    result["geometry_template"] = dict(
        operation="conformer_inputs", engine="pyscf", source_path=frames[0]["path"],
        parameters=dict(review_only=True, gas_frame_sources=frames, charge=charges.pop(), multiplicity=1,
                        single_point_review=dict(unassigned_outputs=list(pins.values()))),
    )
    result["next_action"] = (
        f"仅识别两份 RHF 与 {len(paths)-2} 份 ddCOSMORHF 打印条件,尚未核实同一物种、几何与水介电常数。"
        "在 geometry_template 补独立 smiles、rmsd_angstrom 和必要的 atom_maps。"
        "按 gas_frame_sources 顺序读两帧,用 single_point_review 按打印几何匹配,不按文件顺序认领。"
        "printed_gap_preview 仅为打印值,未验证运行成功。先核实输入来源与水介电常数。"
        "核实运行回执后在 review_template 各来源补实际 exit_code,替换 single_point_review 复读 gas_comparison。"
        "比较同方向的第二帧减第一帧固定几何电子能差,不沿用气相热修正,不是水中自由能或布居。"
        "求溶液平衡比例先查同一水模型下各构象优化与频率,只补缺项,核实极小值、去重、简并度、同温与标准态。"
    )
    if len(paths) == 3:
        result["next_action"] = (
            "只识别一份 ddCOSMORHF 输出,不够比较两个构象。核实来源、溶剂模型与介电常数后,在 geometry_template 补"
            "独立 smiles、rmsd_angstrom 和必要的 atom_maps。只在唯一匹配时查 single_point_review 的 "
            "missing_solvent_candidate,按 gas_source 和 frame_index 定位缺少对应单点记录的气相几何。"
            "未找到不等于未运行,先查其他目录、在途任务及实际退出回执,不自动补算。"
            "回执齐备后,在 review_template 的 gas_sources 和 sources 各补实际 exit_code,"
            "替换 geometry_template.parameters.single_point_review 复读。仅预览 observations 中"
            "与缺项 candidate_id 相同的 run_template,不执行。固定几何电子能不是溶液自由能或布居。"
        )
    return result


def _cantera_branch_preview(request: AutonomousResearchRequest, plan: AutonomousResearchPlan) -> JsonDict | None:
    """Offer a supplied comparison verbatim, without authorizing or dispatching a solve."""
    scope = request.available_resources
    task = scope.get("kinetic_task")
    if (not isinstance(task, dict) or task.get("task_family") != "microkinetics"
            or plan.research_task_kinds != ["ambiguous"] or plan.blockers or plan.steps
            or request.steps or request.recipe_id or request.materials
            or set(scope) - {"project_root", "kinetic_task", "task_id", "logical_task_id"}
            or set(plan.needs_information) - {
                "target_system_missing", "target_property_missing", "research_task_kind_unclear",
                "materials_or_structure_source",
            }):
        return None
    goal = request.research_question
    if (not re.search("分支|分流|选择性|产物比例", goal)
            or not re.search("中间体|吸附态", goal) or not re.search("势垒|能垒|过渡态", goal)
            or re.search("建模|结构|提交|排队|改用|改为|换成|忽略|排除|不用|不要用|不使用", goal)
            or re.search(r"(?:不|别|禁止|跳过|without|exclude|no )[^,。\uff0c;\uff1b]{0,12}cantera", goal, re.I)):
        return None
    from chem_compute_campaign.cantera_kinetics import branch_comparison_inputs
    from chem_compute_campaign.task_evidence import source_issue

    data = task.get("handoff")
    if (source_issue(task) or task.get("warnings") or not isinstance(data, dict)
            or set(data) != {"cantera_compare"} or task.get("schema")
            or any(scope.get(k, task["task_id"]) != task["task_id"] for k in ("task_id", "logical_task_id"))):
        return None
    try:
        conditions, products = branch_comparison_inputs(data["cantera_compare"])
    except (TypeError, ValueError, ArithmeticError):
        return None
    return {
        "comparison_request": {"tool": "chem_compute_campaign_plan_followups", "arguments": {"task": task}},
        "condition_ids": conditions, "selectivity_products": products,
        "next_action": (
            "只预览已给定的 Cantera 对照,未求解。核实同温、进料、初态、时刻与能量参照,"
            "区分中间体稳定与过渡态移动,获准后再调用 comparison_request。逐组检查失败项、"
            "覆盖度、净生成速率和同一组产物的份额,不能据此认定真实机理。"
        ),
    }


def _local_molecular_preview(request: AutonomousResearchRequest, plan: AutonomousResearchPlan) -> JsonDict | None:
    """Resolve existing molecular logs, never an executable project step."""
    from chem_compute_campaign.research_goal_classification import (
        _bond_mode_inventory,
        _conformer_fingerprint_review,
        _conformer_population_review,
        _gas_population_water_gaps,
        _gaussian_opt_to_orca_sp,
        _imaginary_mode_review,
        _minimum_population_inventory,
        _mixed_population_inventory,
        _molecular_output_inventory,
        _new_quantum_run_requested,
        _optimized_conformer_review,
        _peak_evidence_review,
        _peak_identity_review,
        _peak_redraw,
        _peak_shift_inventory,
        _population_ir_review,
        _single_point_geometry_audit,
        _smiles_conformer_ir,
        _vibration_stability_review,
        _water_order_review,
    )

    if (plan.research_task_kinds in (["conformer_screening"], ["conformer_order_review"], ["molecular_minimum_review"])
            and not request.steps
            and not request.recipe_id and not request.materials and not plan.steps and not plan.blockers
            and set(plan.needs_information) <= {"materials_or_structure_source",
                                                f"execution_route_unavailable:{plan.research_task_kinds[0]}"}):
        if plan.research_task_kinds == ["conformer_order_review"]:
            return _conformer_order_preview(request.available_resources)
        return _conformer_search_preview(
            request.research_question, request.available_resources,
            minimum=plan.research_task_kinds == ["molecular_minimum_review"],
            ensemble_ir=_smiles_conformer_ir(request.research_question.casefold()),
        )
    question = request.research_question.casefold()
    imaginary = _imaginary_mode_review(question) and "spectroscopy" in plan.research_task_kinds
    inventory = _molecular_output_inventory(question) and "quantum_output_analysis" in plan.research_task_kinds
    # A surface comparison can start by inspecting a supplied molecular reference
    # without choosing an adsorption structure or claiming model compatibility.
    molecular_reference = (
        re.search(r"气相|气体|\bgas(?:[- ]phase)?\b", question)
        and re.search(r"参考|参照|基准|\breference\b", question)
    )
    pressure_reference = molecular_reference and re.search(r"压力|气压|\bpressure\b", question)
    surface_reference = (
        molecular_reference
        and (plan.research_task_kinds == ["surface_adsorption"]
             or re.search(r"表面|\bsurface\b", question))
    )
    reference_query = (
        plan.research_task_kinds == ["ambiguous"]
        and (surface_reference or pressure_reference
             or re.search(r"(?:参考|参照|基准)(?:的)?能量?|\breference energ(?:y|ies)\b", question))
        and re.search(r"哪个|哪一|哪段|哪项|多少|如何选|怎么选|\b(?:which|what)\b", question)
    )
    gas_reference = (
        (reference_query or (surface_reference and plan.research_task_kinds == ["surface_adsorption"]))
        and not re.search(r"别读|不要打开|不许读|禁止访问|不得|远程|集群|do not access", question)
        and not _new_quantum_run_requested(question)
        and "parameters" not in request.available_resources
    )
    sp_audit = inventory and _single_point_geometry_audit(question)
    minima = inventory and _minimum_population_inventory(question)
    identity = not minima and _optimized_conformer_review(question)
    stability = identity or (not minima and _vibration_stability_review(question))
    scan = next((k for k in ("scan_barrier", "scan_minimum", "scan_ts_candidate") if k in plan.research_task_kinds), None)
    reuse = "conformer_reuse" in plan.research_task_kinds
    candidate_sources = request.available_resources.get("local_outputs")
    if (isinstance(candidate_sources, dict) and not request.steps and not request.recipe_id
            and not request.materials and not plan.steps and not plan.blockers
            and plan.research_task_kinds in (["ambiguous"], ["spectroscopy"])
            and set(plan.needs_information) <= {
                "target_system_missing", "target_property_missing", "research_task_kind_unclear",
                "materials_or_structure_source", "quantum_output_source_scope_conflict",
                "execution_route_unavailable:spectroscopy",
            } and not _new_quantum_run_requested(question)):
        coverage = _ir_coverage_preview(request.available_resources, candidate_sources, question)
        if coverage:
            return coverage
        if "execution_route_unavailable:spectroscopy" not in plan.needs_information:
            isotope = _isotope_stretch_preview(request.available_resources, candidate_sources, question)
            if isotope:
                return isotope
    # V16: a molecular archive may be supplied alongside a periodic geometry
    # or a selected frame. A filename suggests a reader, not a scientific role.
    coordinate_formats = {}
    if isinstance(candidate_sources, dict) and 2 <= len(candidate_sources) <= 100:
        for label, name in candidate_sources.items():
            if isinstance(name, str):
                path = Path(name)
                if path.name.upper() in {"POSCAR", "CONTCAR"} or path.suffix.lower() == ".vasp":
                    coordinate_formats[label] = "vasp"
                elif path.suffix.lower() in {".xyz", ".extxyz"}:
                    coordinate_formats[label] = path.suffix[1:].lower()
    mixed_archive = (
        bool(coordinate_formats) and len(coordinate_formats) < len(candidate_sources)
        and plan.research_task_kinds in (["ambiguous"], ["quantum_output_analysis"])
        and "engine" not in request.available_resources
        and re.search(r"只(?:使用|用|分析|盘点|看|检查|读).{0,8}(?:现有|已有|原有|旧)", question)
        and re.search(r"证据|缺口|缺失|还缺", question)
        and not re.search(r"禁止|不得|不读|别读|不用|不要|不看|排除|远程|集群", question)
        and not _new_quantum_run_requested(question)
    )
    # The objective is a comparison, but the first action on archived branch
    # evidence is inventory. Do not turn file labels into a reaction equation.
    branch_inventory = (
        "thermochemistry" in plan.research_task_kinds
        and set(plan.research_task_kinds) <= {"thermochemistry", "quantum_output_analysis"}
        and (isinstance(request.available_resources.get("optimization_review"), dict)
             or (isinstance(candidate_sources, dict) and len(candidate_sources) >= 2))
        and re.search(r"分支|构象|\b(?:branches|conformers)\b", question)
        and re.search(r"比较|对比|\bcompare\b", question)
        and re.search(r"自由能|gibbs|free energy", question)
        and re.search(r"复用|沿用|(?:别|不要|不必|避免|无需)重算|\breuse\b", question)
        and not re.search(r"水中|溶液|溶剂|水相|表面|过渡态|势垒|集群|远程|别读|禁止访问|不得|"
                          r"\b(?:solvent|aqueous|surface|barrier|transition state|remote)\b", question)
        and not _new_quantum_run_requested(question)
    )
    # Two archives may support a composite G; file order never selects their roles.
    composite_review = (
        isinstance(candidate_sources, dict) and len(candidate_sources) == 2
        and all(isinstance(v, str) for v in candidate_sources.values())
        and len({Path(v) for v in candidate_sources.values()}) == 2
        and plan.research_task_kinds in (["ambiguous"], ["thermochemistry"], ["quantum_output_analysis"])
        and "parameters" not in request.available_resources and not gas_reference and not sp_audit
        and re.search(r"频率|\bfreq(?:uenc(?:y|ies))?\b", question)
        and re.search(r"单点|\bsingle[- ]point\b", question)
        and re.search(r"热修正|热校正|自由能|\bgibbs\b|free energy|thermal correction", question)
        and re.search(r"组合|叠加|合并|拼接|加到|\b(?:combine|composite|add)\b", question)
        and not re.search(r"别读|禁止访问|不得|远程|集群|do not access", question)
        and not _new_quantum_run_requested(question)
    )
    # A follow-up may ask to compare or only to preview the missing water SP.
    # Require one supplied folder; only verified RHF/ddCOSMO contents establish the route.
    folder_gap = (
        isinstance(candidate_sources, dict) and len(candidate_sources) == 1
        and re.search(r"没(?:有)?算|未算|漏算|还缺|缺哪|缺失|缺的|\b(?:missing|not calculated)\b", question)
        and (re.search(r"比较|对比|\bcompare\b", question)
             or (re.search(r"水中|水相|水里|水溶液", question)
                 and "单点" in question and re.search(r"输入|模板", question)))
    )
    media_order = (
        (_water_order_review(question) or re.search(r"气相|\bgas[- ]phase\b", question))
        and re.search(r"水中|水相|水里|水溶液|\b(?:water|aqueous)\b", question)
        and re.search(r"顺序|排序|次序|\b(?:order|ranking)\b", question)
    )
    if (isinstance(candidate_sources, dict) and not request.steps and not request.recipe_id
            and not request.materials and not plan.steps and not plan.blockers
            and plan.research_task_kinds in (["ambiguous"], ["conformer_reuse"])
            and set(plan.needs_information) <= {
                "target_system_missing", "target_property_missing", "research_task_kind_unclear",
                "materials_or_structure_source", "quantum_output_source_scope_conflict",
                "execution_route_unavailable:conformer_reuse", "two_distinct_local_conformer_logs_required",
            }
            and (media_order or folder_gap)
            and not re.search(r"自由能|布居|比例|频率|峰位|红外|拉曼|gibbs|population|free energy|文件顺序|"
                              r"gaussian|orca|vasp|轨迹|动力学|远程|集群|禁止访问|不得|不许|"
                              r"(?:不|别|禁止|do not|never)\s*(?:要)?(?:看|打开|分析|读取?|read|open|analy[sz]e)", question)
            and not _new_quantum_run_requested(question)):
        archived = _archived_media_review(request.available_resources, candidate_sources)
        if archived:
            return archived
    # Three outputs need not be R, P and TS. Never infer the roles from their order.
    activation = (
        isinstance(candidate_sources, dict) and len(candidate_sources) == 3
        and "transition_state_irc" in plan.research_task_kinds
        and set(plan.research_task_kinds) <= {"transition_state_irc", "thermochemistry", "quantum_output_analysis"}
        and re.search(r"(?:两|2)个?反应物|\btwo reactants?\b", question)
        and re.search(r"活化自由能|自由能垒|\bactivation free energy\b", question)
        and not _new_quantum_run_requested(question)
    )
    candidate_gap = (isinstance(candidate_sources, dict) and set(candidate_sources) == {"reactant", "product", "ts"}
                     and "transition_state_irc" in plan.research_task_kinds
                     and re.search(r"能垒|势垒|电子能差|双向|内禀反应坐标|\b(?:barriers?|irc)\b", question)
                     and not _new_quantum_run_requested(question))
    # A selectivity question may not say IRC. Only explicit roles permit a
    # path review; additional files are not automatically assigned to a ligand.
    selectivity_path = (
        isinstance(candidate_sources, dict) and {"reactant", "product", "ts"} <= candidate_sources.keys()
        and plan.research_task_kinds in (["ambiguous"], ["transition_state_irc"])
        and re.search(r"路径|通路|反应路线|\bpathways?\b", question)
        and re.search(r"选择性|\bselectivity\b", question)
        and not re.search(r"别读|不得|禁止访问|集群|远程|do not access", question)
        and not _new_quantum_run_requested(question)
    )
    endpoint_roles = (
        isinstance(candidate_sources, dict)
        and set(candidate_sources) in ({"forward", "reverse", "reactant", "product"}, {"irc", "reactant", "product"})
    )
    # A follow-up may omit "IRC". Explicit role labels define what to inspect,
    # not which minimum either trajectory must reach.
    connection_query = re.search(
        r"连[接的到着]|通向|端点|两端|终点|哪.+产物|\b(?:connects?|endpoints?|leads? to)\b", question,
    )
    endpoint_context = (
        endpoint_roles and plan.research_task_kinds == ["ambiguous"]
        and connection_query
        and re.search(r"构型|构象|结构|极小值|\b(?:structures?|geometries|conformers?|minima)\b", question)
        and not _new_quantum_run_requested(question)
    )
    isotope_rates = (
        isinstance(candidate_sources, dict) and len(candidate_sources) >= 2
        and plan.research_task_kinds in (["ambiguous"], ["quantum_output_analysis"])
        and re.search(r"氘|同位素|\b(?:isotope|kie|deuteration)\b", question)
        and re.search(r"动力学同位素|速率|反应.{0,4}[慢快]|减慢|加快|\b(?:kie|rates?|slower|faster)\b", question)
        and not re.search(r"整体|总体|总反应|总速率|选择性|反应网络|\b(?:overall|selectivity|network)\b", question)
        and not _new_quantum_run_requested(question)
    )
    archived_energies = (
        plan.research_task_kinds == ["ambiguous"]
        and isinstance(candidate_sources, dict) and len(candidate_sources) == 2
        and re.search(r"构象|\bconformers?\b", question)
        and re.search(r"能量|电子能|自由能|\benerg(?:y|ies)\b", question)
        and re.search(r"比较|对比|比一?下|核对|\bcompare\b", question)
        and not re.search(r"别读|勿读|禁止|不得|不读|远程|集群|水相|水中|水里|溶液|溶剂|\b(?:water|solvent|solution|aqueous)\b", question)
        and not _new_quantum_run_requested(question)
    )
    stability = stability or archived_energies
    local_kinds = ["transition_state_irc"] if endpoint_context or activation or selectivity_path else plan.research_task_kinds
    if archived_energies or isotope_rates or mixed_archive or branch_inventory or composite_review or (gas_reference and reference_query):
        local_kinds = ["quantum_output_analysis"]
    reaction_identity = (
        endpoint_roles and "transition_state_irc" in plan.research_task_kinds
        and re.search(r"两边|两支|两个方向|双向|正反向|\bboth (?:directions|branches)\b", question)
        and re.search(r"(?:这[个条]?|预期的?|目标|同一[个条]?)反应(?!物)|\b(?:this|same|target|intended) reaction\b", question)
        and not _new_quantum_run_requested(question)
    )
    saddle_review = (
        "transition_state_irc" in plan.research_task_kinds
        and (candidate_sources is None or (isinstance(candidate_sources, dict) and len(candidate_sources) == 1))
        and re.search(r"过渡态|\btransition[- ]state\b", question)
        and re.search(r"确认|核实|验证|是不是|对不对|成键|断键|虚频|\b(?:confirm|verify|intended|correct)\b", question)
        and not re.search(r"内禀反应坐标|路径|端点|两端|扫描|\b(?:irc|endpoints?|scan)\b", question)
        and not _new_quantum_run_requested(question)
    )
    irc = (selectivity_path or activation or saddle_review or candidate_gap or reaction_identity
           or ("transition_state_irc" in local_kinds and connection_query))
    transfer = "fixed_geometry_review" in plan.research_task_kinds
    inventory = inventory or composite_review or branch_inventory or mixed_archive or isotope_rates
    kind = (local_kinds[0] if gas_reference else
            "fixed_geometry_review" if transfer else "transition_state_irc" if irc else
            "conformer_reuse" if reuse else "quantum_output_analysis" if stability or inventory else
            scan or "spectroscopy")
    if (request.steps or request.recipe_id or request.materials or plan.steps or plan.blockers
            or kind not in local_kinds or set(local_kinds) - {kind, "quantum_output_analysis"}):
        return None
    scope = request.available_resources
    sources = scope.get("local_outputs", {"log": scope.get("log_path")})
    if not isinstance(sources, dict) or not 1 <= len(sources) <= 100:
        return None
    if gas_reference and len(sources) != 1 and (
        not surface_reference or len(sources) != 2 or not all(isinstance(v, str) for v in sources.values())
        or len({Path(v) for v in sources.values()}) != 2
    ):
        return None
    inventory = inventory or gas_reference
    if transfer and (len(sources) != 1 or "engine" in scope
                     or re.search(r"(?:别|勿|不|不要|禁止)\s*(?:读|打开|分析|使用)", question)):
        return None
    if sp_audit and (len(sources) != 2 or not all(isinstance(v, str) for v in sources.values())
                     or len({Path(v) for v in sources.values()}) != 2 or "parameters" in scope):
        return None
    shared_irc = irc and (len(sources) == 1 or set(sources) == {"irc", "reactant", "product"})
    if (irc and not (shared_irc or activation or candidate_gap or selectivity_path)
            and set(sources) != {"forward", "reverse", "reactant", "product"}):
        return None
    batch = len(sources) > 1
    if ((scan or imaginary) and batch) or (stability and len(sources) != 2):
        return None
    ambient_bands = (
        re.search(r"[两二2](?:个|种)构象|\btwo conformers?\b", question)
        and re.search(r"室温|常温|\b(?:room|ambient) temperature\b", question)
        and re.search(r"看得?到|可见|观察|明显|\b(?:visible|observ\w*|prominent)\b", question)
        and re.search(r"峰|谱带|\b(?:peaks?|bands?)\b", question)
    )
    contribution = (
        re.search(r"构象|\bconformers?\b", question)
        and re.search(r"峰|谱带|\b(?:peaks?|bands?)\b", question)
        and re.search(r"贡献|\bcontribut\w*\b", question)
    )
    # A change of temperature can require new thermal weights, not new lines.
    # Inventory both supplied files, without assuming they represent conformers.
    temperature_bands = (
        re.search(r"旧结果|已有|复用|沿用|\b(?:reuse|existing|previous)\b", question)
        and re.search(r"换温|温度|\d\s*(?:k(?:elvin)?|开尔文)(?![a-z])", question)
    )
    thermal_ir = bool(
        kind == "spectroscopy" and len(sources) == 2 and not imaginary
        and re.search(r"红外|\b(?:ir|infrared)\b", question)
        and (contribution or (re.search(r"气相|\bgas[- ]phase\b", question) and (ambient_bands or temperature_bands)))
        and not re.search(r"溶剂|水相|水里|水中|溶液|同位素|\b(?:water|aqueous|solvent|solution|isotope)\b", question)
        and not _new_quantum_run_requested(question)
    )
    distinguish_ir = bool(
        kind == "spectroscopy" and len(sources) == 2 and not (thermal_ir or imaginary)
        and re.search(r"构象|\bconformers?\b", question)
        and re.search(r"红外|\b(?:ir|infrared)\b", question)
        and re.search(r"区分|识别|辨别|\b(?:distinguish|discriminate)\w*\b", question)
        and not _new_quantum_run_requested(question)
    )
    # A single-log question with several supplied files remains ambiguous.
    pair_ir = distinguish_ir and re.search(r"[两二2]种构象|\btwo conformers\b", question)
    cross_medium = bool(
        kind == "spectroscopy" and 2 <= len(sources) <= 3
        and re.search(r"气相|\bgas[- ]phase\b", question)
        and re.search(r"溶液|水相|\b(?:aqueous|solution)\b", question)
        and re.search(r"红外|\b(?:ir|infrared)\b", question)
        and re.search(r"(?:同一|相同)(?:个|种|的)?构象|\bsame conformer\b", question)
        and not re.search(r"拉曼|同位素|氘|布居|比例|\b(?:raman|isotope|population)\b", question)
        and not _new_quantum_run_requested(question)
    )
    fingerprint = 2 <= len(sources) <= 5 and _conformer_fingerprint_review(question)
    # An experimental IR trace and a theory receipt supply peak positions;
    # the researcher need not pick a wavenumber before inspecting candidates.
    trace_review = (
        len(sources) == 2 and "红外" in question
        and re.search(r"实验|实测", question) and re.search(r"理论|计算", question)
        and re.search(r"比较|对比|对照|匹配|对应|归属", question)
        and not re.search(r"拉曼|同位素|氘|布居|比例|叠图|绘图|重画|\b(?:raman|isotope|population)\b", question)
        and not _new_quantum_run_requested(question)
    )
    peak_identity = (kind == "spectroscopy"
                     and (cross_medium or fingerprint or trace_review
                          or (len(sources) == 2 and _peak_identity_review(question)))
                     and any(isinstance(v, str) and v.lower().endswith(".csv") for v in sources.values()))
    modes = kind == "spectroscopy" and len(sources) == 2 and _bond_mode_inventory(question)
    if batch and not (archived_energies or isotope_rates or mixed_archive or composite_review or irc or reuse or minima or sp_audit or thermal_ir or pair_ir or peak_identity
                      or (modes and "另一份" in question)) and not re.search(
        r"分别|逐个|逐份|逐一|各自|这些|多份|一批|批量|所有|哪些文件|比较|对比|[两二三四五六七八九十0-9][份个]|"
        r"\b(?:each|these|both|compare|separately|logs|outputs|files)\b", question,
    ):
        return None
    # Resolve only the missing requirements of the generic new-calculation
    # and two-conformer routes. Never consume a separate clarification.
    resolved = {
        "materials_or_structure_source", f"execution_route_unavailable:{kind}",
        "composite_execution_route_unavailable", "quantum_output_engine_required",
        "quantum_output_source_scope_conflict", "two_distinct_local_conformer_logs_required",
    }
    if archived_energies or isotope_rates or mixed_archive or endpoint_context or selectivity_path or reference_query or composite_review:
        resolved.update({"target_system_missing", "target_property_missing", "research_task_kind_unclear"})
    if batch:
        resolved.add("multiple_quantum_output_engines_required")
    workload = inventory and "parameters" in scope
    if branch_inventory and scope.get("engine") == "orca":
        # ORCA lacks the planner's new thermochemistry route, not archive review.
        resolved.add("requested_engine_route_unavailable")
    if workload and scope.get("engine") in ("gaussian", "orca"):
        resolved.add(f"{scope['engine']}_log_path_required")
    if set(plan.needs_information) - resolved:
        return None
    from chem_compute_campaign.autonomous_tool_steps import _requested_engine

    requested, conflicts = _requested_engine(request)
    if transfer and conflicts == ["requested_engine_conflict"] and _gaussian_opt_to_orca_sp(question):
        # Source role is still checked against the local bytes before any handoff.
        requested, conflicts = "orca", []
    population = thermal_ir or (reuse and _conformer_population_review(question))
    guard = question.replace("已收敛", "") if population else question
    if not mixed_archive and "vasp" in guard:
        return None
    if re.search(r"拉曼|raman|收敛|convergence|不看|不要读|不读取|"
                 r"(?:不要|禁止|不许|do not|don't|never)\s*(?:看|打开|分析|读取?|read|open|analy[sz]e)", guard):
        return None
    allowed = {"project_root", "workspace_root", "engine", "backend", "log_path", "local_outputs"}
    if population and (not batch or "parameters" in scope):
        return None
    gas_to_water = (reuse and not batch and "source_path" not in scope
                    and re.search(r"单点|\bsingle[- ]point\b", question)
                    and re.search(r"气相|\bgas[- ]phase\b", question)
                    and re.search(r"水溶液|水相|水中|水里|\b(?:water|aqueous)\b", question)
                    and not _new_quantum_run_requested(question))
    if gas_to_water:
        allowed.add("parameters")
    window = _raw_ir_window(question) if kind == "spectroscopy" and not batch else None
    peak_check = kind == "spectroscopy" and not batch and (
        _peak_evidence_review(question) or (window and not _new_quantum_run_requested(question))
    )
    gas_stability = archived_energies or (stability and not (identity or inventory) and len(sources) == 2
                     and re.search(r"气相|\bgas[- ]phase\b", question)
                     and re.search(r"构象|\bconformers?\b", question)
                     and not re.search(r"电子能|单点|溶液|溶剂|水中|水相|electronic|solvent", question))
    log_review = (population or gas_stability or distinguish_ir or gas_to_water or peak_check
                  or (reuse and _water_order_review(question) and len(sources) == 2))
    if log_review and len({Path(v) for v in sources.values() if isinstance(v, str)}) != len(sources):
        return None
    if workload or (reuse and (not log_review or "source_path" in scope)):
        source = scope.get("source_path")
        if (not isinstance(source, str) or Path(source).is_absolute() or ".." in Path(source).parts
                or Path(source).suffix.lower() not in {".xyz", ".extxyz", ".sdf", ".mol"}
                or conflicts or scope.get("backend", "local") != "local"):
            return None
        if workload:
            handoff = _gas_workload_handoff(scope, requested, inventory=True)
            if handoff and branch_inventory:
                from chem_compute_campaign.autonomous_analysis_scope import (
                    conformer_conditions_match,
                )

                policy = handoff["workload_request"]["parameters"]["workload_review"]
                # The inventory has no pressure policy; never substitute an engine default.
                target = policy.get("temperature_k", float("nan"))
                if type(target) not in (int, float) or not conformer_conditions_match(
                    request.research_question, target, float("nan")
                ):
                    return None
                if "child_review" in policy:
                    policy["preview_unverified_inputs"] = True
                handoff["next_action"] += (
                    "缺项看 unverified_input_previews,只预览原模型输入,不保证目标温压。"
                    "先核实分支身份、计量和约束。复用振动不代表热校正可用;核同温、压力及参考态后再比较自由能。"
                    "不可由构象数推断分支、简并度或选择性。"
                )
            return handoff
        if "parameters" in scope:
            if requested == "pyscf":
                params = scope["parameters"]
                if (not isinstance(params, dict) or params.get("review_only") is not True
                        or set(scope) - {"project_root", "workspace_root", "source_path", "backend", "engine", "parameters"}
                        or not isinstance(params.get("single_point_review"), dict)):
                    return None
                policy = params["single_point_review"]
                if (not isinstance(policy.get("selection"), dict)
                        or not isinstance(policy.get("electronic_model"), dict)
                        or not isinstance(policy.get("sources", {}), dict)):
                    return None
                return {
                    "server": "visualization", "tool": "visualization_molecular_analysis",
                    "workload_request": {"operation": "conformer_inputs", "engine": "pyscf",
                                         "source_path": source, "parameters": params},
                    "next_action": (
                        "执行只读 workload_request,按 single_point_review.observations 的 candidate_id "
                        "复用已核实的水相单点。run_template 表示缺回执,不代表未运行;先找已有日志、在途任务,"
                        "确认缺项且已获授权才补算。仅比较固定几何电子能。水相自由能还缺水中优化、"
                        "极小值频率与同温度、标准态的热修正,不沿用气相热修正。"
                    ),
                }
            return _gas_workload_handoff(scope, requested)
        allowed.add("source_path")
    separate_phases = population and _gas_population_water_gaps(question)
    media_review = separate_phases or (reuse and _water_order_review(question))
    compare_media = media_review and "source_path" in scope and len(sources) == 4
    solvent_inventory = reuse and "source_path" in scope and (
        len(sources) <= 2 or compare_media or (media_review and len(sources) == 3))
    allowed_engines = ("gaussian", "orca", "pyscf") if log_review or solvent_inventory else ("gaussian", "orca")
    if (set(scope) - allowed
            or (conflicts and (not batch or "engine" in scope))
            or (requested is not None and requested not in allowed_engines)
            or ("engine" in scope and scope["engine"] not in allowed_engines)
            or scope.get("backend", "local") != "local"
            or ("log_path" in scope) == ("local_outputs" in scope)):
        return None
    if peak_identity:
        if (requested is not None or "engine" in scope or conflicts
                or re.search(r"缩放|校正|容差|分辨率|±|\b(?:scale|resolution|tolerance)\b", question)):
            return None
        from servers.spectroscopy import _duplicate_ir_mode, _ir_csv, _ir_mode

        traces = [v for v in sources.values() if isinstance(v, str) and v.lower().endswith(".csv")]
        receipts = [v for v in sources.values() if isinstance(v, str) and v.lower().endswith(".json")]
        if len(traces) != 1 or len(receipts) != len(sources) - 1:
            return None
        try:
            receipt_modes = [_ir_mode(scope["project_root"], path) for path in receipts]
            _, trace, _ = _ir_csv(scope["project_root"], traces[0])
        except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError):
            return None
        if _duplicate_ir_mode(receipt_modes):
            return None
        evidence = dict(theory=receipt_modes[0]) if len(receipt_modes) == 1 else dict(theories=receipt_modes)
        return dict(
            independent_sources=dict(trace=trace, **evidence), comparison_performed=False,
            identity_confirmed=False, instrument_resolution_cm1=None,
            **(dict(medium_verified=False, population_inferred=False) if cross_medium or fingerprint else {}),
            comparison_template=dict(server="spectroscopy", tool="spectroscopy_compare_experiment", arguments=dict(
                computed_ir_files=receipts, experimental_csv=trace["path"], frequency_scale=1, tolerance=25,
            )),
            next_action=(
                "先核实 CSV 是否实测红外、样品条件和回执分子。补 project_root,用 comparison_template "
                "回查各份摘要与所有邻峰。默认未缩放、±25 cm⁻¹ 仅为候选筛查,请按独立依据复核容差与缩放。"
                "若多个峰共享 candidate_indices 中的同一编号,该编号只代表一个理论候选,不能重复计证或确认来自同一振动。"
                "采样间隔、理论显示线宽都不是仪器分辨率。单峰吻合不能证明身份,需核对其他特征峰与参照谱。"
                + ("题述气相与溶液条件尚未由文件证实。核实相态、溶剂、浓度、温度及氢键影响。"
                   "气相选峰只作位置参考,不是溶液全谱。对照其他构象的独立指纹带与同条件参照;"
                   "保留容差内全部候选,展宽重叠或最近峰均不能确定同一构象或丰度。" if cross_medium else "")
                + ("每份回执仅有一支带强度的模式,不是全谱。用 input_digests 回查各自几何和模式来源,"
                   "不同构象的 mode_1based 相同不证明模式对应。另查指纹区独立模式,不要把同一模式的"
                   "邻峰或重复导出当作多条证据。核实介质、分辨率和强度后再判断可区分性,不据此归属构象或比例。"
                   if fingerprint else "")
            ),
        )
    if kind == "spectroscopy" and not batch and _peak_redraw(question):
        label, path = next(iter(sources.items()))
        if isinstance(path, str) and path.lower().endswith(".json") and requested is None:
            from servers.spectroscopy import _ir_mode

            try:
                mode = _ir_mode(scope["project_root"], path, allow_area_only=True)
            except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError):
                return None
            window = _raw_ir_window(question, ir_receipt=True)
            if not window or not window[0] <= mode["raw"] <= window[1]:
                return None
            width, center = mode["fwhm_cm1"], mode["raw"]
            grid = dict(x_min=max(0., center-4*width), x_max=center+4*width, step=width/50) if width else {}
            display = "沿用存档显示线宽。" if width else "只有积分强度,需明确显示用 fwhm 和局部网格,不能猜线宽。"
            return dict(
                independent_sources={label: mode}, comparison_performed=False,
                broadening_template=dict(server="spectroscopy", tool="spectroscopy_broaden_ir", arguments=dict(
                    computed_ir_files=[path], expected_sha256=mode["sha256"], overlay=True,
                    **grid,
                )),
                next_action=(
                    "核实回执摘要、分子、模型和模式。给 broadening_template 补 project_root。" + display
                    + "仅重画一支未缩放理论线,不是全谱或实验。确认保存后把 overlay_document 交给 "
                    "visualization_scientific_plot 的 save 和 export,使用新文件名。"
                ),
            )
    if modes and len({Path(v) for v in sources.values() if isinstance(v, str)}) != 2:
        return None
    unspecified_shift = False
    if not any((transfer, inventory, imaginary, irc, reuse, stability, scan)) and not re.search(
        r"红外|(?<![a-z0-9_])(?:infrared|ir)(?![a-z0-9_])", question,
    ):
        if not peak_check and (not batch or not (modes or _peak_shift_inventory(question))):
            return None
        unspecified_shift = True
    mixed_population = inventory and _mixed_population_inventory(question)
    if not (stability or mixed_population or gas_reference or composite_review or branch_inventory or activation) and re.search(r"自由能|gibbs|free energy", question):
        return None
    if batch and any(not label.strip() or len(label) > 128 for label in sources):
        return None

    from chem_compute_ops.project_application import ProjectApplication
    from chem_compute_ops.project_file_store import ProjectFileStore
    from mcp_campaign_tools import _quantum_stream_engine

    app = ProjectApplication(scope["project_root"])
    files = ProjectFileStore(app.project_root, app.authority_context["evidence_root"],
                             durable_store=app.durable_store, protection_snapshot=app.protection_snapshot)
    routes: JsonDict = {}
    solvent_logs = []
    conditions: JsonDict = {}
    named = set(re.findall(r"(?<![a-z0-9_])(gaussian|orca|vasp|md|gromacs)(?![a-z0-9_])", question))
    for label, path in sources.items():
        if mixed_archive and label in coordinate_formats:
            fmt = coordinate_formats[label]
            if named and not named.intersection({"vasp"} if fmt == "vasp" else {"md", "gromacs"}):
                routes[label] = {"reason": "outside_requested_engines"}
                continue
            try:
                with files.open_binary(path) as stream:
                    if stream.seek(0, 2) > 16 * 1024 * 1024:
                        routes[label] = {"reason": "coordinate_preview_size_limit"}
                        continue
                    stream.seek(0)
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except (ValueError, OSError):
                routes[label] = {"reason": "local_structure_unreadable"}
                continue
            routes[label] = {
                "path": path, "expected_sha256": digest, "scope": "geometry_only_origin_unverified",
                "structure_request": {"server": "structure", "tool": "structure_check_connectivity",
                                      "arguments": {"structure_path": str(app.project_root / path), "input_format": fmt}},
            }
            continue
        hess = modes and isinstance(path, str) and path.lower().endswith(".hess")
        gas_text = (population or gas_stability) and len(sources) == 2 and isinstance(path, str) and path.lower().endswith(".txt")
        if not hess and not gas_text and (not isinstance(path, str) or not path.lower().endswith((".log", ".out"))):
            if not batch or stability or reuse or irc:
                return None
            routes[label] = {"reason": "local_log_path_required" if inventory else "local_ir_log_path_required"}
            continue
        try:
            with files.open_binary(path) as stream:
                if gas_text:
                    if not re.match(rb"PySCF version [\w.+-]+\r?\n", stream.read(128)):
                        return None
                    stream.seek(0)
                engine = _quantum_stream_engine(stream)
                if gas_reference or composite_review:
                    stream.seek(0)
                    reference_digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if transfer:
                    return _orca_sp_from_gaussian(stream, path, engine)
                if hess:
                    # Identify the container only; the native importer validates the mode table.
                    stream.seek(0)
                    sections = set(re.findall(
                        rb"(?m)^[ \t]*\$(atoms|vibrational_frequencies|normal_modes)[ \t]*\r?$",
                        stream.read(16 * 1024 * 1024).lower(),
                    ))
                    engine = "orca" if engine is None and len(sections) == 3 else None
                if (log_review or solvent_inventory) and not conflicts and engine is None and requested in (None, "pyscf"):
                    stream.seek(0)
                    header = stream.read(16384)
                    if re.search(rb"(?m)^PySCF version [0-9]", header):
                        if re.search(rb"(?m)^method = ddCOSMORHF\r?$", header):
                            solvent_logs.append(label)
                        stream.seek(0)
                        if peak_check or gas_to_water or population or gas_stability or distinguish_ir or (media_review and len(sources) <= 3):
                            raw = stream.read(16 * 1024 * 1024 + 1)
                            if len(raw) <= 16 * 1024 * 1024:
                                digest = hashlib.sha256(raw).hexdigest()
                                conditions[label] = _pyscf_reported_conditions(
                                    raw, include_symmetry=thermal_ir, modes=distinguish_ir or thermal_ir,
                                    energies=bool(archived_energies),
                                )
                            elif peak_check or gas_to_water or population or gas_stability:
                                return None
                            else:
                                stream.seek(0)
                                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                                conditions[label] = {"reason": "condition_preview_size_limit"}
                        else:
                            digest = hashlib.file_digest(stream, "sha256").hexdigest()
                        routes[label] = dict(engine="pyscf", path=path, expected_sha256=digest)
                        if peak_check:
                            return _peak_receipt_handoff(raw, routes, conditions, label, not unspecified_shift, window)
                        if gas_to_water:
                            try:
                                from chem_compute_campaign.pyscf_ensemble import (
                                    gas_structure_preview,
                                )
                            except ImportError:
                                preview = {"reason": "pyscf_analysis_dependencies_missing"}
                            else:
                                preview = gas_structure_preview(
                                    raw, conditions[label], scope.get("parameters"),
                                    read=lambda name: _read_solvent_receipt(files, name),
                                )
                            if "electronic_comparison" in preview:
                                advice = ("复用匹配回执,无需重算。water_minus_gas_kj_mol 是同一几何的水相减气相"
                                          "单点电子能差,不是溶剂化自由能或布居。")
                            elif isinstance(scope.get("parameters"), dict) and "solvent_source" in scope["parameters"]:
                                advice = ("先按 reason 核对来源、同一几何和模型,有 solvent_source_template 时核实摘要、"
                                          "填实际退出码重查。优先查找匹配回执,不重做气相优化。")
                            else:
                                advice = ("核实 ddCOSMO、水介电常数和原退出码后,按 parameters_template 填 parameters。"
                                          "已有水相日志时优先在 parameters.solvent_source 给 path,再核实摘要与退出码。"
                                          "run_template 仅预览,核实缺项、在途任务、环境和新目录,另获授权后才执行。")
                            return dict(
                                independent_sources=routes, reported_conditions=conditions,
                                single_point_preview=preview, comparison_performed="electronic_comparison" in preview,
                                next_action=(
                                    "核对原任务气相条件、正常退出、末帧与零基 atom_map。按原顺序固定气相几何,"
                                    "只复用结构、电荷、自旋和经确认的方法基组。气相电子能、频率与热修正不是水相结果;"
                                    "水相自由能另需对应优化、频率和统一温度与标准态。"
                                    + advice
                                ),
                            )
                        continue
        except (ValueError, OSError):
            if transfer or stability or reuse or irc:
                return None
            if not batch:
                raise
            routes[label] = {"reason": "local_log_unreadable" if inventory else "local_ir_log_unreadable"}
            continue
        if mixed_archive and named and engine in {"gaussian", "orca"} and engine not in named:
            routes[label] = {"reason": "outside_requested_engines"}
            continue
        if engine not in {"gaussian", "orca"} or (requested and requested != engine):
            if not batch or stability or reuse or irc:
                return None
            prefix = "" if inventory else "ir_"
            routes[label] = {"reason": prefix + ("engine_conflict" if engine else "engine_unidentified")}
            continue
        if gas_to_water or (peak_check and unspecified_shift):
            return None
        if imaginary or saddle_review:
            source = dict(engine=engine, path=path, include_evidence=True,
                          level="SCF" if engine == "gaussian" else "FINAL")
            return {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": {label: source},
                "summary_request": {"operation": "output_summaries", "parameters": {
                    "sources": [source], "imaginary_review": True,
                }},
                "next_action": (
                    "执行 summary_request,核实目标任务段、同一末帧、约束、优化收敛和完整频率。"
                    "看 rows[0].imaginary_review.negative_count,只有一支虚频仍只是候选。"
                    "对每支 modes 的 vibration_request 设置 parameters.frame_count=4,核实原子映射后比较 "
                    "frames[1] 与 frames[3] 中预期成断键的距离变化。正负号可互换,不能只看主运动原子。"
                    "缺位移先找同源模式;缺目标先确认反应物、产物和预期键变化。"
                    "还需同一过渡态出发的双向 IRC、两端优化及极小值频率与目标结构匹配,不能据此认定连接性。"
                    if saddle_review else
                    "执行 summary_request,核对任务段、最终几何、约束和优化收敛。查看 rows[0].imaginary_review.modes "
                    "的 leading_atoms 和 vibration_request,缺位移先找对应的振动数据,不按固定频率阈值判真伪。"
                    "若目标是极小值,整体平移或转动为主时先复核数值精度、积分网格和 Hessian;柔性扭转也可能是真实负曲率。"
                    "未收敛或明确内坐标变化时,考虑沿模式正负小幅位移分别更严优化并复算频率,核查是否回到同一结构。"
                    "未核实前不称极小值或过渡态,不自动重算。"
                ),
            }
        if scan:
            if engine != "gaussian":
                return None
            route = _scan_minimum_handoff(path)
            if scan == "scan_ts_candidate":
                route["stationary_check"] = {"server": "gaussian", "tool": "gaussian_gate_transition_state"}
                route["next_action"] = (
                    "扫描最高点不是已验证的过渡态。用 import_request 导入,把 document 传给 trajectory_template。"
                    "核实段、扫描轴和已弛豫点,按 scan_peak_review.branches 分开往返;对照各支最高能帧与"
                    " brackets 里的 peak.frame_index。端点、平台或缺少两侧较低点时先补采样,不拿别的峰代替。"
                    "保留并列候选。获准后分别用 candidate_export_template 传 document、新 .extxyz output_path、"
                    "parameters.frame_index 和 optimization_candidate(核实 smiles、rmsd_angstrom、atom_map)。"
                    "核对 frame_origins 和电荷多重度,沿 candidate_preview_template 只读复核无扫描约束的 TS 起点。"
                    "需另有无约束鞍点优化与同级频率输出才能用 stationary_check (path) 查驻点与唯一虚频,"
                    "并检查振动方向。双向 IRC 和两端再优化、频率及目标身份另核,单虚频不足以证明连接。不提交。"
                )
            elif scan == "scan_barrier":
                route.pop("candidate_export_template")
                route["next_action"] = (
                    "用 import_request 核验扫描,刚性或未完成优化的点不作弛豫势垒。将 document 传入 "
                    "trajectory_template,需图时另给新的 plot_path。核对 scan_source 与 scan_peak_review。"
                    "仅按 branches 分列同向采样范围,用 brackets 的两侧升高量和建议加密角度;"
                    "未核实扫描轴或未夹住峰时不报越峰高度。不拼接往返支,不认定过渡态或自由能垒。"
                )
            return route
        if stability or reuse or irc or inventory:
            routes[label] = dict(engine=engine, path=path, include_evidence=True,
                                 level="SCF" if engine == "gaussian" else "FINAL")
            if gas_reference or composite_review:
                routes[label]["expected_sha256"] = reference_digest
        elif unspecified_shift:
            routes[label] = {"import_request": {"operation": "import", "engine": engine, "source_path": path}}
        else:
            routes[label] = _ir_handoff(engine, path)
    if archived_energies and (len(conditions) != 2 or solvent_logs):
        return None
    if gas_stability and conditions:
        if len(conditions) != 2:
            return None
        reuse = population = True
    # Even when the question omits engine names, a single-engine ensemble
    # request cannot represent one Gaussian and one ORCA source.
    if population and {r.get("engine") for r in routes.values()} == {"gaussian", "orca"}:
        mixed_population = True
    if inventory or mixed_population:
        recognized = [r for r in routes.values() if "engine" in r]
        if not recognized:
            return None
        handoff = {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "independent_sources": routes, "comparison_performed": False, "inventory_only": True,
            "summary_request": {"operation": "output_summaries", "parameters": {
                "sources": recognized, "include_thermal_sources": True, "detail": "compact",
            }},
        }
        if mixed_archive:
            handoff["next_action"] = (
                "只读 summary_request,逐文件核实段、方法基组、电子态、介质、几何与频率。"
                "逐项查看 independent_sources;有 reason 的列为未核,不要略去。对结构单独调用 structure_request,"
                "核对 identity_record.source_sha256 与 expected_sha256、原子映射、晶胞和周期性。"
                "结构名不证明相别。VASP 几何不证明收敛或能量,需配套输入和 OUTCAR 等原始输出。"
                "MD 选帧不能证明采样统计,需来源轨迹、拓扑、帧号和条件。跨相或不同模型不拼能量。"
                "分列能回答的问题与证据缺口,不认定机理,不提交。"
            )
            return handoff
        if gas_reference or composite_review or isotope_rates:
            handoff["summary_request"]["parameters"].pop("detail")
        if isotope_rates:
            return {
                **handoff,
                "rate_tool": {"server": "reaction-profile", "tool": "reaction_profile_isotope_rates"},
                "next_action": (
                    "先只读 summary_request,按 path 和段核对 thermal_source、evidence.geometry 的原子顺序与"
                    "isotope_masses_amu。核实替换位点、角色和 atom_map,不按文件名猜 H/D。"
                    "同引擎、模型、电子态、温度和标准态下,用 reaction_free_energies 的 parameters.cases "
                    "分别给出 H、D 的反应物、产物、TS 和双向 IRC,检查构象、简并度、完整频率与成断键。"
                    "位点不明或缺态只列缺项。将完整 molecular.cycles.v1 原样传给 rate_tool 的 molecular,"
                    "pairs 指定 numerator=H、denominator=D(对应 case id)。核实比较状态和正反方向,"
                    "forward.rate_ratio 是单步 k_H/k_D;harmonic_zpe 不再加到自由能垒。"
                    "局部峰移不等于速率变化,单步速率比不能判定整体选择性。"
                ),
            }
        if composite_review:
            handoff["next_action"] = (
                "只读 summary_request,多段复查 segment_review_request。核实终止和 route,不按顺序猜角色。"
                "同一引擎内,先核优化收敛、频率完整性、极小值、温压和标准态。只用频率段自己的 G-E,不重复加零点能。"
                "单点核对 energy_selection,SCF 不等于相关能。先明确接受组合近似,再用 reaction_free_energies。"
                "频率段 thermal_source 用作构象来源,另有优化段时绑定 optimization。"
                "另把指定单点的 thermal_source 放入该构象的 single_point,显式给 single_point_model "
                "(method,basis,environment,max_rmsd_angstrom)。核对原子映射、电荷自旋和同一几何。"
                "仅 used 行核验 single_point.energy_hartree + thermal_correction_hartree,另列标准态等修正。"
                "异介质不能据此认定溶液自由能。缺来源或跨引擎不拼接。"
            )
            return handoff
        if gas_reference:
            handoff.update(
                reference_compatibility="unverified",
                next_action=(
                    "执行 summary_request 只读参照候选,未选定能量。默认仅看末段,多段用 segment_review_request "
                    "逐段核对;超限按 progress.segment 从 0 至末段指定 segment_index 分批复核。核对各段终止、route、"
                    "电子态和 evidence.geometry 的物种、同位素及气相条件。核对 energy_selection 与 energy_hartree,"
                    "SCF 不一定是最终相关能。查 printed_electronic.correlated_total_hartree,用对应 level 复核该段。"
                    "看 evidence.vibrations 与 thermochemistry 的温压、零点能和热修正;"
                    "缺频率或未核实极小值不推自由能。G-E 已含零点能,不可再加。"
                    "跨段先核原子映射、几何、电荷和自旋;优化及单点两段可用 single_point_geometry_review。"
                    "只用频率段自己的 G-E,另配单点须有明确组合方案,不能混称同级结果。"
                    + ("同温理想气体从 1 atm 到 1 bar 时,核温压后用 reaction_free_energies 的 ensemble_only=true,"
                       "environment=gas,reference=1atm,target=1bar,按频率段 thermal_source 复核极小值。"
                       "standard_shift_hartree 是每分子的 Gibbs 差,不改电子能;每个 H 对 H2 取一半。"
                       if pressure_reference else "")
                    + ("按路径与摘要逐份核对 independent_sources,不可按新旧或文件顺序选择。"
                       "同几何同方法不等于热修正可互换;核 isotope_masses_amu、温压与标准态,缺失则待证。"
                       if batch else "")
                    + ("" if not surface_reference else
                    "按反应计量扣除整分子电子能,例如每吸附一个 H 扣 1/2 E(H2),不是孤立 H 原子能。"
                    "先查干净表面与吸附态结构和能量、同一电子方法及能量基准下的气相参照。"
                    "不同方法的总能不能直接相减;另用气相热修正须说明近似并核对温度、压力和标准态。")
                ),
            )
            return handoff
        if sp_audit:
            handoff["next_action"] = (
                "按 summary_request 逐份核实引擎、路径、sha256、段号、终止和优化收敛,确认哪段是优化、哪段是单点,"
                "多段先看 single_point_geometry_review.segment_inventory,末段频率不代表优化段。"
                "核实 candidate_role 和 route,多个候选不猜。将目标优化和单点两项的 source 原样替换 summary_request.parameters.sources 再查。"
                "只查几何先看 single_point_geometry_review:按打印原序刚体对齐,另核同元素映射。"
                "按精度评估 max_rmsd_angstrom 和单点内部 sp_internal_max_rmsd_angstrom,不假设方法相同。"
                "只查几何无需导出或填模型。另需电子态核验时才给 import_template 补 engine、source_path 和优化段 segment_index。"
                "获准后用 export_template 加 document、新 output_path 和 parameters.frame_index 导出该帧。"
                "用 verification_template 核对两个来源各自相对该帧的 rmsd_angstrom 与 blockers,检查能量对应帧。"
                "电荷、自旋、基组、方法、溶剂及同位素另核;几何一致不证明来源或能量可比,模型不同也不等于几何不同。"
            )
            if len(recognized) == 2:
                handoff["summary_request"]["parameters"]["single_point_geometry_review"] = True
                handoff["import_template"] = dict(operation="import")
                handoff["export_template"] = dict(operation="export_data", format="xyz")
                handoff["verification_template"] = dict(
                    server="gaussian", tool="gaussian_compare_electronic_states",
                    arguments=dict(candidates=[dict(id=f"log-{i}", source=dict(engine=r["engine"], path=r["path"]))
                                               for i, r in enumerate(recognized)]),
                    required_model_fields=["method", "basis", "environment"],
                    required_source_fields=["sha256", "segment_index", "role"],
                    roles=["optimization", "single_point"],
                    required_candidate_fields=["charge", "multiplicity"],
                    required_arguments=["project_root", "geometry_path", "geometry_sha256", "model",
                                        "spin_tolerance", "max_rmsd_angstrom"],
                )
            else:
                handoff["next_action"] = "先用 summary_request 核对已识别来源,补齐未识别或不可读的文件后再查几何。"
            return handoff
        if mixed_population and not minima:
            if len(recognized) == len(sources) == 2:
                handoff["summary_request"]["parameters"]["conformer_identity_review"] = True
            handoff["next_action"] = (
                "用 summary_request 按 path、段号和摘要核实实际引擎及终止情况,不要按文件顺序配对。"
                "thermal_source 只固定来源。核对 evidence.geometry.state、终态连接、同位素与去重;"
                "若缺优化证据先找原优化记录。相同极小值的两次计算不能作为两个构象。"
                "若返回 common_model_review,先看 differing_fields 和 unconfirmed_fields。"
                "按原输入核对 printed,给 optimization_review_template 补各自 required_for_review 后只读复核;"
                "保留完整 route,不替换原模型。ready 只表示输入可准备;先查 printed_frequency_source,不自动重算。"
                "比较 route 的方法、基组、色散及溶剂设置,核对 evidence.vibrations 的虚频与模式完整性、"
                "evidence.thermochemistry 的温度与压力,另核标准态及热修正约定。缺条件不推定一致。"
                "仅温压不同先查同条件的表或从可核验频率重算热项。模型不一致先选共同口径,"
                "查找并复用匹配的优化、频率和单点,只补不匹配或缺失的阶段。"
                "不同引擎名本身不能判定可比性。reaction_free_energies 每次只接受一种引擎,"
                "不可混填或把各自单成员权重拼成布居。仅经核实的同条件自由能和简并度可用于平衡预测。"
            )
            return handoff
        if minima:
            return {
                **handoff,
                "optimization_settings_template": {"geometry_review": {"symmetry_aware": True}},
                "ensemble_template": {"operation": "reaction_free_energies", "parameters": {"ensemble_only": True}},
                "next_action": (
                    "逐份核实 summary_request 的段号、收敛及频率,按引擎、物种、电子态与模型分组。"
                    "先只对优化来源复用 summary_request,补 output_stem 及 parameters.optimization_review[engine]:"
                    "按原记录给 optimization_settings_template 补 smiles、charge、multiplicity、electronic_model、资源及"
                    "geometry_review.rmsd_angstrom,检查原子对应、同位素和立体化学。"
                    "几何近似只提示重复,不是极小值证明。按来源和终态几何配对,不按文件名。"
                    "确认温压、标准态、介质和无虚频后,按组补齐 ensemble_template 的 engine 与条件。"
                    "species 各组给 minimum、smiles、atomnos、电荷、多重度及 RMSD 阈值;conformers "
                    "复制频率 thermal_source,optimization 用配对优化 thermal_source 加 max_rmsd_angstrom。"
                    "每个极小值需独立依据的正整数 degeneracy,不取文件数。缺依据只报几何分组。"
                    "检查 duplicate_optimized_geometry、映射与排除项,partial 仅对应已接受子集。"
                ),
            }
        return {
            **handoff,
            "next_action": (
                "执行 summary_request,按 path 对回 independent_sources。标有 reason 的文件另查原件。"
                "默认仅当前段,多段按 segment_index 另查。核对 route、终止和收敛;未结束先查在途任务或完整日志。"
                "thermal_source 仅固定来源,不代表热化学已通过。"
                "优化看 optimization_converged;频率看 evidence.vibrations 和 thermochemistry,缺温度先找原表。"
                "单点查 energy_selection;Gaussian SCF 仅参考能,相关方法按原段和哈希指定实际 level 复读。"
                "核实目标、物种、电子态、几何、模型和条件后再配对,不按文件名拼接。"
                "若有原气相任务证据,按引擎分组再问同一问题,用以下 available_resources 替换 local_outputs:"
                "engine、source_path、output_stem、原 Opt parameters(含 selection)、sources(优化日志与 candidate_id)、"
                "optimization_review(按引擎提供模型和 geometry_review)、child_review(sources 含 input_path、"
                "candidate_id、level 和输出路径,以及 max_rmsd_angstrom)。用摘要和原回执核对来源,不猜归属。"
                "有目标温度可在对应 optimization_review 提供 temperature_k。只读核对,证据不全不预设整批重算。"
            ),
        }
    if irc:
        if len({r["engine"] for r in routes.values()}) != 1 or len({Path(p) for p in sources.values()}) != len(sources):
            return None
        if activation:
            return {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": routes, "comparison_performed": False, "inventory_only": True,
                "summary_request": {"operation": "output_summaries", "parameters": {
                    "sources": list(routes.values()), "include_thermal_sources": True, "imaginary_review": True,
                }},
                **({"candidate_template": {
                    "operation": "reaction_free_energies", "engine": "gaussian",
                    "parameters": {"reactions": [dict(label="candidate", candidate_only=True)]},
                }} if next(iter(routes.values()))["engine"] == "gaussian" else {}),
                "next_action": (
                    "先调 summary_request 按 thermal_source 固定各段。核实两个独立反应物及计量,不要把另一构象或"
                    "预反应复合物算作第二个反应物。核实原子、同位素和电荷守恒、自旋面、同法同介质及优化收敛。"
                    "查 evidence.thermochemistry 的 Gibbs 总值、温度和压力,不拿 SCF 或热修正代替总值。"
                    "仅当 A+B 各一份独立分子且条件一致时,候选差为 G(TS)-G(A)-G(B),分子数变化为 -1;"
                    "理想气体从 1 atm 换到 1 M 时净减 RT ln(c°RT/p°),不重复校正,不代表溶剂化。"
                    "核实完整频率、极小值无虚频、候选恰一支目标虚频,查 imaginary_review 的位移方向。"
                    "有 candidate_template 时明确方法、基组、介质、temperature_k、reference 和 target。"
                    "用 thermal_source 补 species (各单一驻点、明确单位权重),在 reactions[0] 填 reactants 计量与 ts 物种名。"
                    "仅看 candidate_gibbs_difference;路径仍 blocked。"
                    "补查双向 IRC、两端优化极小值及与目标反应物和产物的对应;缺连接性不报已验证活化自由能。"
                ),
            }
        if selectivity_path:
            if routes["ts"]["engine"] != "gaussian":
                return None
            directions = ("forward", "reverse")
            return {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": routes, "comparison_performed": False, "inventory_only": True,
                "path_sources": {k: {"path": sources[k]} for k in directions if k in sources},
                "missing_direction_labels": [k for k in directions if k not in sources],
                "unassigned_sources": sorted(set(sources) - {"reactant", "product", "ts", *directions}),
                "summary_request": {"operation": "output_summaries", "parameters": {
                    "sources": list(routes.values()), "include_thermal_sources": True, "imaginary_review": True,
                }},
                "reaction_template": {"operation": "reaction_free_energies", "engine": "gaussian",
                                      "parameters": {"reactions": [{"label": "candidate", "ts": "ts"}]}},
                "next_action": (
                    "先执行 summary_request,按路径和 thermal_source 固定段。核实两端优化极小值、候选 TS "
                    "唯一虚频及 imaginary_review 位移是否符合预期成断键。逐份核实 unassigned_sources 的配体、"
                    "分支和物种,去重后保留各低能构象及有依据的简并度。核实电荷、自旋、约束、方法、基组、"
                    "介质、同温和标准态后补 reaction_template 的 species、反应计量和热化学条件。"
                    "两方向均有证据时,在 TS 构象的 irc.sources 填 forward、reverse、reactant、product 的"
                    "固定来源和 atom_map,补电子态、目标键表及几何判据。按已有依据设 parameters.irc_min_abs_mode_overlap,"
                    "核对 irc_mode_alignment 两支初动反向、irc_sides 与目标两端相符,不按文件名定方向。"
                    "缺方向先查归档,不填无证据的 irc。未核实不报路径能垒;单一路径不能解释选择性,"
                    "还需同条件竞争路径、构象权重与动力学依据。不提交。"
                ),
            }
        if candidate_gap:
            return {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": routes, "comparison_performed": False,
                "summary_request": {"operation": "output_summaries", "parameters": {
                    "sources": list(routes.values()), "include_thermal_sources": True,
                }},
                "reaction_template": {"operation": "reaction_free_energies", "engine": routes["ts"]["engine"],
                                      "parameters": {"reactions": [dict(label="candidate", reactants={"reactant": 1},
                                                                         products={"product": 1}, ts="ts")]}},
                "next_action": (
                    "先调 summary_request,核实末态、唯一虚频及原子映射。用 thermal_source 固定各自来源,"
                    "按原计算补 reaction_template 的 species、方法、基组、介质、温度和标准态。"
                    "缺 IRC 时不填 irc,路径仍 blocked。仅看 candidate_electronic_differences 的候选 TS 减各极小值,"
                    "不是活化自由能。核实虚频方向,查双向 IRC 和两端优化极小值后再确认连接性。"
                    "先查两个方向的已有任务与日志。确认需写输入后用 irc_prepare_template,补新 output_stem、"
                    "min_imaginary_cm1、max_steps 与引擎资源,directions 只留缺失方向。不要按方向猜端点。"
                    "该路线用原 TS 末帧新建输入,不读取或续用旧检查点;不要在旧作业目录覆盖同名文件。"
                ),
            }
        if shared_irc:
            if next(iter(routes.values()))["engine"] != "gaussian":
                return None
            handoff: JsonDict = {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": routes, "comparison_performed": False,
                "path_request": {"operation": "irc_endpoints", "engine": "gaussian",
                                 "source_path": sources["irc"] if batch else next(iter(sources.values())),
                                 "parameters": {"review_bidirectional": True}},
                "next_action": (
                    "先调 path_request。多作业需核对 path_candidates 行号和路线,指定 segment_index 并用 "
                    "parameters.expected_sha256 固定原日志。path_only 仅为两支末帧,不是极小值。"
                    "用返回的 path_sources 核实两支 atom_map,在 irc_endpoints 加入独立优化频率的"
                    "两端、预期键表、共同模型及几何判据后再匹配;不要预设方向或宣称已验证过渡态。"
                ),
            }
            if batch:
                handoff["summary_request"] = {"operation": "output_summaries", "parameters": {
                    "sources": [routes["reactant"], routes["product"]], "qst2_review": {},
                }}
                handoff["next_action"] += "用 summary_request 核查目标端点;确认断成键与映射后可沿用 irc_endpoint_template。"
            return handoff
        return {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "independent_sources": routes, "comparison_performed": False,
            "summary_request": {"operation": "output_summaries", "parameters": {
                "sources": [routes["reactant"], routes["product"]], "qst2_review": {},
            }},
            "path_sources": {role: {"path": sources[role]} for role in ("forward", "reverse")},
            "next_action": (
                "先用 summary_request 读取候选端点的 qst2_review.frames,固定两端 source。若连接改变,"
                "在 qst2_review 按反应物零基编号核实 broken_bonds、formed_bonds,复查同元素映射后"
                "明确 product_atom_mapping。用返回的 irc_endpoint_template 补入 path_sources 及各自"
                "经核实的 atom_map、共同 electronic_model、bond_scale 与 max_rmsd_angstrom。"
                "不预设正反支归属。仅 IRC 末帧不能代替优化及频率,匹配也不证明起点就是该过渡态。"
                "受阻时先按 failed_source、recovery 核查对应方向或极小值。未核查的一侧不等于缺失,不要整批重跑。"
            ),
        }
    if distinguish_ir and conditions:
        if len(conditions) != len(sources):
            return None
        return {
            "independent_sources": routes, "reported_conditions": conditions,
            "comparison_performed": False, "intensities_verified": False,
            "broadening_template": {"server": "spectroscopy", "tool": "spectroscopy_broaden_ir",
                                    "arguments": {"equal_amounts_preview": True}},
            "next_action": (
                "raw_cm1 是各自打印的未缩放波数,按数组下标对应 PySCF 零基模式号,不是红外强度或极小值证明。"
                "按 expected_sha256 核实原输出、收敛与几何;复核物种、模型和介质。用位移确认模式,不按峰序对应。"
                "先找各自偶极导数与模式存档,按原始几何与模式文件摘要、mode_1based 和波数核实。"
                "给 broadening_template 补 project_root、computed_ir_files 两份已核实的单模式 JSON、"
                "共同 x_min、x_max、step 和 fwhm。比较 spectra 的 raw、km_mol 和不同展宽的 strict_maxima_cm1。"
                "等量假设不代表布居,局部峰不代表全谱。缺强度只列波数,实验窗口还需核对缩放、介质和分辨率。"
            ),
        }
    if reuse or (thermal_ir and conditions):
        if thermal_ir and len(conditions) != len(sources):
            return None
        guidance = (
            "先核实介质、同一物种、电荷与自旋、方法、极小值和完整频率,去重并确认简并度。"
            "室温不指定唯一温度,列明原表温度、压力和标准态,确认目标条件后用 reaction_free_energies "
            "查看 conformers 的 relative_g_kj_mol 与 weight。仅为已纳入构象的模型布居,不是实测。"
            "条件不符先找匹配的热化学表;仅缺目标温度时优先复用已验证几何和频率,不重跑优化。"
            if population else
            "按介质分别核对同一物种、电荷、自旋、简并度、去重、方法和溶剂模型,只比较同一种能量的排序。"
            "气相几何只作水中优化初猜;水中自由能还需对应极小值、频率热修正、统一温度与标准态。"
            "1 atm 转 1 M 不是溶剂化。明确接受近似时才比较固定气相几何的水中单点电子能,不能当水中自由能。"
        )
        if population and not thermal_ir and _population_ir_review(question):
            guidance += (
                "先确认是否适用热平衡;不确定时仅作条件预测。按同一终态和模型绑定各自的模式与积分强度。"
                "两份单模式存档可用 spectroscopy_broaden_ir 统一展宽。等量预览不是布居加权;"
                "按核实的 weight 乘各自未归一的曲线再相加,不要再乘简并度。"
                "两支峰不代表全谱,还需核查邻峰、分辨率和噪声,不能由峰高反推丰度。"
            )
        if any(r["engine"] == "pyscf" for r in routes.values()):
            if not all(r["engine"] == "pyscf" for r in routes.values()):
                return None
            paired = None
            if solvent_logs and (not population or (
                separate_phases and solvent_inventory and len(routes) - len(solvent_logs) == 2
            )):
                partial = media_review and len(solvent_logs) < len(routes) < 4
                gas_pair = partial and len(routes) - len(solvent_logs) == 2
                if partial:
                    # Keep every source visible, but do not treat an unmatched gas
                    # calculation as the second solvent point or as a correction.
                    guidance = (
                        "ddCOSMO 标记仅供定位,先确认介质与介电常数。一份溶剂单点不足以排序两个构象。"
                        "仅核对同一模型的两个溶剂单点才可比较固定几何电子能;其余记录单列。"
                        "不能直接拼接气相热校正算溶液比例。即使明确允许近似订正,也需逐构象匹配几何和"
                        "能量基准,注明假设,不可当作已验证的溶液布居。" + guidance
                    )
                    if not solvent_inventory:
                        return dict(independent_sources=routes, reported_conditions=conditions,
                                    comparison_performed=False, population_inferred=False,
                                    next_action="先取两构象原始几何 source_path 和运行回执,不按文件名配对。" + guidance)
                elif (not solvent_inventory or len(solvent_logs) > 2
                      or len(solvent_logs) != (2 if compare_media else len(routes))):
                    return None
                try:
                    with files.open_binary(scope["source_path"]) as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                except (ValueError, OSError):
                    return None
                paired = {
                    "server": "visualization", "tool": "visualization_molecular_analysis",
                    "independent_sources": routes, "comparison_performed": False,
                    **({"reported_conditions": conditions, "population_inferred": False} if partial else {}),
                    "geometry_template": {"operation": "conformer_inputs", "engine": "pyscf",
                        "source_path": scope["source_path"], "parameters": {
                            "expected_sha256": digest, "review_only": True,
                            "single_point_review": {"unassigned_outputs": [
                                dict(path=r["path"], expected_sha256=r["expected_sha256"]) for label, r in routes.items()
                                if not partial or gas_pair or label in solvent_logs
                            ]},
                        }},
                    "next_action": (
                        "在 geometry_template 补齐核实的 smiles、charge、multiplicity、rmsd_angstrom 和必要的 atom_maps。"
                        "读取 single_point_review 的匹配候选;不按文件名或先后认领。核实来源、电子模型及实际 exit_code 后"
                        "才用 review_template 替换 single_point_review 并复读。未匹配不代表没运行。"
                        + ("核实两份气相与水相记录对应的构象,先读 gas_second_minus_first_kj_mol。"
                           "仅对缺水相回执的构象查看 run_template,先查已有结果与在途任务,不重算气相。"
                           if gas_pair else "")
                        + ("两种介质都按同一 selection 的第二项减第一项,检查 gas_comparison。"
                           "不能直接从单点能差或叠加气相热修正推水中构象比例。先查已有水中优化与频率,只补确认缺项。" if compare_media else "")
                        + guidance
                    ),
                }
                if not separate_phases:
                    return paired
            if not log_review:
                return None
            handoff = {
                "server": "visualization", "tool": "visualization_molecular_analysis",
                "independent_sources": routes, "comparison_performed": False,
            }
            if population:
                handoff["reported_conditions"] = conditions
                if separate_phases:
                    handoff.update(solvent_candidates=solvent_logs, population_inferred=False)
                    if paired:
                        handoff["geometry_template"] = paired["geometry_template"]
                    guidance = (
                        "气相仅按同一物种不同极小值、已核实的简并度和热平衡假设估计。简并度未知只给假设情景,"
                        "转动对称数不是构象简并度。水中单点不能直接加气相热修正算水相布居。"
                        "先查水中各构象同模型优化、频率、热修正与统一温度和标准态,只补确实缺的证据。"
                        + (paired["next_action"] if paired else "水相单点另核原几何、模型和回执。" + guidance)
                    )
                    routes = {k: r for k, r in routes.items() if k not in solvent_logs}
                    conditions = {k: conditions[k] for k in routes}
                    if len(routes) < 2:
                        handoff["next_action"] = "至少还需核实两个不同气相极小值的频率记录。" + guidance
                        return handoff
                guidance = (
                    "按来源核对 reported_conditions 与原始输入。空值表示未确认,不默认气相、中性或具体室温。"
                    "打印值不是目标条件,也不证明极小值或任务成功。" + guidance
                )
                fields = ("charge", "spin", "temperature_k", "pressure_pa", "method", "basis")
                if thermal_ir:
                    handoff.update(intensities_verified=False, population_inferred=False)
                    guidance = (
                        "室温不是唯一温度。raw_cm1 仅是未缩放谐频,不是强度;不能按频率或丰度判断可见峰。"
                        "先找各自原始模式与有来源的积分强度(km/mol),按终态几何、模型、模式摘要和模式号核对。"
                        "缺强度先查偶极导数;有原 Hessian 和方向时仅补目标模式缺的正负位移偶极。"
                        "若有匹配的两份单模式峰表,用 computed_ir_files 和共同展宽 fwhm。"
                        "仅同物种不同极小值且假设热平衡时计算布居。逐份核对终态、质量和转动对称数,后者不是构象简并度。"
                        "仅换温且同为 1 atm 时回验原表 H、G,再用目标 temperature_k 重算 RRHO 热项,不重算 Hessian。"
                        "将新 parameters、analysis_id 与 mode_sources 交给 spectroscopy_broaden_ir 的 equilibrium_scenario,"
                        "不要沿用旧权重或重复加权。两支谱线不是完整热谱,不预测热带或非谐位移。"
                    )
                    if contribution:
                        guidance += (
                            "先核实实验介质、温度、分辨率与峰窗。用 spectroscopy_compare_experiment 查缩放和重叠候选。"
                            "只在未缩放同一坐标轴上,用 equilibrium_scenario.window_cm1 比较各行 window_km_mol。"
                            "用合理线宽复核排序;缺强度、峰错位、重叠或排序翻转时不能据此唯一归属或反推丰度。"
                        )
                missing = [key for key in fields if any(v.get(key) is None for v in conditions.values())]
                if thermal_ir and any(not v.get("rotational_symmetry_number") for v in conditions.values()):
                    missing.append("rotational_symmetry_number")
                conflicting = [key for key in fields if len({v.get(key) for v in conditions.values()}) > 1
                               and key not in missing]
                handoff.update(missing_or_ambiguous=["environment", *missing], differing_conditions=conflicting)
                if archived_energies:
                    handoff.update(archived_energy_inventory=True, exit_codes_verified=False,
                                   scientifically_qualified=False, population_inferred=False)
                    handoff["next_action"] = (
                        "先逐份查看 reported_conditions 中的电子能与 RRHO G (Hartree),两份都未提供退出回执。"
                        "按 independent_sources 的摘要追查实际退出码与输入,不据打印值认定任务成功或可复用。"
                    )
                    if (missing or conflicting or any(v.get("energy_review_issue") or v["pressure_pa"] != 101325
                                                      for v in conditions.values())):
                        handoff["next_action"] += "核实各文件的原始记录与差异,条件不齐不合并比较。"
                        return handoff
                if ((solvent_logs and not separate_phases) or missing or set(conflicting) - {"temperature_k"}
                        or any(v["spin"] != 0 or v["method"] != "RHF" for v in conditions.values())):
                    handoff["next_action"] = ("先找同一电子态与模型的完整频率、热化学记录和输入回执;"
                                              "单点不产生布居。" + guidance)
                    return handoff
                if (not (thermal_ir or separate_phases or conflicting) and len(routes) == 2
                        and all(c["pressure_pa"] == 101325 for c in conditions.values())):
                    pins = [dict(path=r["path"], expected_sha256=r["expected_sha256"]) for r in routes.values()]
                    handoff["geometry_template"] = dict(
                        operation="conformer_inputs", engine="pyscf", source_path=pins[0]["path"],
                        parameters=dict(review_only=True, gas_frame_sources=pins,
                                        charge=next(iter(conditions.values()))["charge"], multiplicity=1),
                    )
            if archived_energies:
                handoff["next_action"] += (
                    "仅确认同物种、气相和原表温度后,补 environment=gas、temperature_k、独立 smiles、"
                    "rmsd_angstrom 和必要的 atom_maps。按 frame_index 看第二帧减第一帧的打印电子能差与 G 差,不是布居。"
                )
                return handoff
            handoff["gas_template"] = {
                "operation": "reaction_free_energies", "engine": "pyscf",
                "parameters": {"ensemble_only": True},
            }
            if thermal_ir:
                handoff["broadening_template"] = {
                    "server": "spectroscopy", "tool": "spectroscopy_broaden_ir",
                    "arguments": {"equilibrium_scenario": {}},
                }
            if thermal_ir and all(c["pressure_pa"] == 101325 for c in conditions.values()):
                handoff["temperature_change_options"] = {"recompute_rrho_at_temperature": True}
            handoff["next_action"] = (
                "逐份核实 PySCF 记录是否为气相闭壳层 RHF 极小值。仅此时用 gas_template,"
                "按独立来源的 path 与 expected_sha256 绑定原始 pyscf_fragment、exit_code、简并度,"
                "补齐 species、方法基组和热化学条件。该入口不读取水相 RRHO。" + guidance
            )
            if population:
                handoff["member_templates"] = {
                    label: {"path": r["path"], "expected_sha256": r["expected_sha256"]}
                    for label, r in routes.items()
                }
                handoff["next_action"] += (
                    "重复导出不是简并度,简并度不一致先复核。过渡态不计入极小值布居,虚频本身不证明过渡态。"
                    "逐份补齐 member_templates 后放入 species 下同一物种的 conformers 列表,不按顺序认领回执。"
                    "确认气相后才填 environment=gas。仅同一气相 1 atm 标准态可在核实原表后选 recompute_rrho_at_temperature=true。"
                )
                if "geometry_template" in handoff:
                    handoff["next_action"] += (
                        "同温 1 atm 且确认气相时,先给 geometry_template 补 environment=gas、temperature_k、独立"
                        " smiles、rmsd_angstrom 及必要的 atom_maps。按 frame_index 核对末帧与原始构型。"
                        "printed_gibbs_preview 仅是打印 RRHO G 第二帧减第一帧,不证明运行成功或平衡布居。"
                    )
            else:
                handoff["gas_template"]["parameters"]["environment"] = "gas"
            if not population and "source_path" in scope:
                handoff["next_action"] += (
                    "若确认固定几何的 RHF/ddCOSMO 近似,用 geometry_template 复核起点,再给 "
                    "parameters.single_point_review={selection,electronic_model},核对基组和介电常数。"
                    "run_template 需另行授权;取得日志后按 candidate_id 回填 sources,不作热校正。"
                )
                handoff["geometry_template"] = {"operation": "conformer_inputs", "engine": "pyscf",
                    "source_path": scope["source_path"], "parameters": {"review_only": True}}
            return handoff
        return {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "independent_sources": routes, **({"source_path": scope["source_path"]} if "source_path" in scope else {}),
            "summary_request": {"operation": "output_summaries", "parameters": {
                "sources": list(routes.values()), "include_thermal_sources": True, "detail": "compact",
            }},
            "next_action": (
                "先执行 summary_request 分清优化、频率与单点,核对标题、模型和来源。"
                + ("" if population else
                   "取回原气相构象的 engine、output_stem、parameters(含 selection)、sources、"
                   "optimization_review 和已有 child_review 后再核对工作量。")
                + guidance
            ),
        }
    if stability:
        if len({Path(r["path"]) for r in routes.values()}) != 2:
            return None
        return {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "independent_sources": routes, "comparison_performed": False,
            "summary_request": {"operation": "output_summaries",
                                "parameters": {"sources": list(routes.values()), "detail": "compact",
                                               **({"conformer_identity_review": True, "include_thermal_sources": True} if identity else {})}},
            "next_action": (
                "用 summary_request 查看 conformer_identity_review 的终态连接和氢归属。不同连接按独立物种"
                "复核,不合并布居;同连接仍需核对立体化学、同位素、重复结构、模型和驻点,不直接排序。"
                "查 frames 的 minimum_modes 和 common_model_review (若有)。几何重合且条件核实一致才按一组保留两份来源,"
                "不按文件数赋简并度;若需另一构象,先确认有可变构象并查其他起点。"
                "仅缺频率先找匹配记录,没有才按独立代表补频率;已有完整正频先复用,虚频或证据异常先诊断。"
                if identity else
                "先调用 summary_request 分列读取两份结果。energy_hartree 是指定层级的电子能,不是自由能。"
                "先核对物种、电荷、自旋、几何和方法/基组、介质及引擎约定;跨引擎不自动相减。"
                "仅比较电子能时不要加入热校正。若比较 Gibbs 自由能,先明确共同温度和参考压力,"
                "检查 evidence.thermochemistry 和 vibrations。用 reaction_free_energies 核实驻点和条件;"
                "ORCA 多表仅在目标温度唯一时按温度选表。缺表先查已有频率能否补热化学分析,"
                "不沿用不同条件的自由能,不直接重投。若有原始构象选择和输入输出回执,用 conformer_inputs "
                "的 review_only、workload_review.child_review 和 workload_review.temperature_k 核对缺口;"
                "新增作业数为零不代表热校正已完成。"
            ),
        }
    if not batch:
        return next(iter(routes.values()))
    if not any("import_request" in route for route in routes.values()):
        return None
    if modes:
        for route in routes.values():
            source = route.get("import_request", {})
            if source.get("engine") == "orca" and not source["source_path"].lower().endswith(".hess"):
                route["mode_review_blocker"] = "same_run_orca_hess_required"
        ready = all("import_request" in r and "mode_review_blocker" not in r for r in routes.values())
        return {
            "server": "visualization", "tool": "visualization_molecular_analysis",
            "independent_sources": routes, "comparison_performed": False,
            "spectrum_kind_confirmed": not unspecified_shift,
            **({"mode_template": {"operation": "ir", "parameters": {
                "fwhm": 10, "stretch_comparison": {"comparison_kind": "mode"}}}} if ready else {}),
            "next_action": (
                "按标签分别调用 import_request 核实来源和频率段。ir 在此仅复核振动对应,不推定红外活性。"
                + ("获准后将两份分别存到新的 output_path。用 mode_template,左文档填 path,右文档填 "
                   "parameters.stretch_comparison.path。按两侧 data.atomnos 与几何核实左侧零基 bond 和从左到右的"
                   "完整 atom_map,填入 stretch_comparison。键或原子对应不唯一不猜。仅 stretch_review 为 "
                   "candidate 时查看两侧 index、投影、重叠、mass_changes 与右减左未缩放波数差,不按峰序配对。"
                   "不同分子仅筛查同类局部伸缩时改用 comparison_kind=local_bond,不填 atom_map,"
                   "分别核实零基 bond 与 right_bond (元素顺序一致)。只比较各自投影和原始波数,不认定同一模式。"
                   if ready else "先查 reason 或 mode_review_blocker。ORCA .out 可查 printed_vibrations,但不能仅凭峰位配对。"
                   "先从同一频率任务归档找含 $atoms、$vibrational_frequencies 和 $normal_modes 的 .hess,"
                   "核实运行来源、原子顺序、质量、几何与完整频率表,同名或近频不证明同源。"
                   "Gaussian 侧查 vibration_masses_u 与 vibdisps。缺证据或近简并时不作唯一归属。")
                + "缺方向或质量、模式混合时分列报告。核实电荷、自旋、模型及介质,不把波数差直接归因。"
            ),
        }
    if unspecified_shift and not all("import_request" in r for r in routes.values()):
        return None
    stretch = ""
    if len(routes) == 2 and all(r.get("import_request", {}).get("engine") == "gaussian" for r in routes.values()):
        stretch = (
            "两份 Gaussian 同位素伸缩可分别 import 到新 output_path,以左侧存档为 path 调 ir,"
            "在 parameters 填 fwhm 及 stretch_comparison={path:右侧存档,bond:左侧零基键,atom_map:左到右映射}。"
            "复核 stretch_review 的 mass_changes、重叠和模型,仅 candidate 可参考 left/right.index,"
            "不按相邻峰认领,零强度不称可见峰。"
        )
    return {
        "independent_sources": routes, "comparison_performed": False,
        **({"spectrum_kind_confirmed": False} if unspecified_shift else {}),
        "next_action": (
            ("按 independent_sources 逐份执行 import_request,核实段号、谱种与目标峰。不能凭谱图二字认定红外;"
             "有多种解释时先确认。以下仅适用于已确认的红外谱。"
             if unspecified_shift else
             "按 independent_sources 逐份执行各自的 import_request → ir_template,保留来源标签、哈希及段号。")
            + stretch
            + "有 reason 的来源先核对项目内路径和程序标记,不替代其他来源。缺强度先查对应频率段的 IR 表,"
            "仅有峰位时不推断峰强。比较前核对物种、几何、电荷与自旋、方法/基组、介质、缩放、"
            "展宽与单位;条件不一致或缺证据时分列报告,不自动叠加、加权或重算。"
            "条件核实后可用 spectra_batch 的 sources 和 plot_path 叠图。comparisons 需 pairs 和"
            " assignment_evidence,不能按序号自动配峰。delta_x 为缩放后差值,原始频率和离散强度"
            "分别看 delta_frequency_cm1、delta_intensity_km_mol,不要用归一峰高代替强度。"
        ),
    }


def _scan_minimum_handoff(path: str) -> JsonDict:
    """Leave source, scan and candidate validation to the existing molecular operations."""
    return {
        "server": "visualization", "tool": "visualization_molecular_analysis",
        "import_request": {"operation": "import", "engine": "gaussian", "source_path": path,
                           "parameters": {"relaxed_scan": True}},
        "trajectory_template": {"operation": "trajectory"},
        "candidate_export_template": {"operation": "export_data", "format": "xyz"},
        "next_action": (
            "同一 project_root 下调用 import_request,将原始 document 传入 trajectory_template。"
            "只查 frames 中所有 lowest_sampled=true 的 coordinates、energy_hartree、scan_point 和从零起的 frame_index。"
            "核对段号、normal_termination、completed_prefix 与 constraints.axis_review;未完成时仅限已完成点。"
            "缺少扫描原子定义时不猜角度,有冲突先核对原表;不能用末帧或中间 SCF 替代。"
            "若需导出候选,将原始 document 传入 candidate_export_template,指定新的 .extxyz output_path 和"
            " parameters.frame_index、parameters.optimization_candidate (核实 smiles、rmsd_angstrom 和必要的 atom_map)。"
            "按返回的 candidate_preview_template 预览无约束 Opt 起点。采样最低不代表自由极小值,不提交计算。"
        ),
    }


def _ir_handoff(engine: str, path: str) -> JsonDict:
    guidance = (
        "多段日志只在 source.optimization_link.status=matched 时归属所列优化,并核对是否是目标段;"
        "否则仅报告所读段。"
        if engine == "gaussian" else
        "核对 source.segment_index 和 source.vibration_review。先查其中 printed_frequency_scale_factor,"
        "缺失不推定为 1,不要重复缩放。未正常结束、存在失败标记、只有初始频率或"
        "多张频率表时仅作探索,不能据此认定优化后光谱。无可用谱时核对 data.printed_vibrations 和"
        " data.ir_intensity_unavailable_reason,不要把缺表当作无活性。"
    )
    return {
        "server": "visualization", "tool": "visualization_molecular_analysis",
        "import_request": {"operation": "import", "engine": engine, "source_path": path},
        "ir_template": {"operation": "ir", "parameters": {"fwhm": 10}},
        "next_action": (
            "按同一 project_root 调用 import_request,将返回的 document 传给 ir_template.document。"
            f"{guidance}读取 sticks 的 frequency_cm1、weight 和 stick_unit;零强度不是可见峰,"
            "缺失强度不能补零。10 cm⁻¹ 仅为显示展宽,不提交计算。"
            "整体偏移先对照原表 frequency_cm1 和显示 x、scale_factor,核实参照单位、模式归属、"
            "同位素质量、方法/基组和介质;不按峰序配对,不自动缩放、当作实测或重算。"
        ),
    }


def _orchestrate_captured_research(arguments: JsonDict) -> JsonDict:
    from chem_compute_campaign.autonomous_orchestration import (
        AutonomousResearchRequest,
        AutonomousToolStep,
        build_autonomous_research_plan,
        orchestrate_autonomous_research,
    )
    from chem_compute_campaign.research_goal_classification import launch_restricted, preview_only
    from chem_compute_campaign.workflow_recipe_registry import get_default_workflow_recipe_registry
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    try:
        project_root = _research_project_root(arguments)
    except (ValueError, TypeError, OSError) as exc:
        return _research_blocked(str(exc))
    recipe_registry = get_default_workflow_recipe_registry()
    recipe_id = arguments.get("recipe_id")
    execution_backend = arguments.get("execution_backend", "direct")
    if execution_backend not in {"direct", "queue"}:
        return _research_blocked("workflow_execution_backend_not_supported")
    if execution_backend == "queue" and (
        not isinstance(recipe_id, str)
        or (not recipe_id.startswith("vasp.") and recipe_id not in REGISTERED_RECIPE_IDS)
    ):
        return _research_blocked("workflow_queue_requires_registered_recipe")
    dispatch_limit = arguments.get("dispatch_limit", 1)
    if type(dispatch_limit) is not int or not 0 <= dispatch_limit <= 20:
        return _research_blocked("workflow_queue_dispatch_limit_invalid")
    if recipe_id is not None:
        if not isinstance(recipe_id, str):
            return _research_blocked("workflow_recipe_not_registered")
        try:
            recipe_registry.recipe(recipe_id, mode="preview")
        except (ValueError, TypeError) as exc:
            return _research_blocked(str(exc))
    recipe_inputs = arguments.get("recipe_inputs", {})
    if not isinstance(recipe_inputs, dict):
        return _research_blocked("workflow_recipe_inputs_invalid")
    try:
        resources = dict(arguments.get("available_resources") or {})
        if not resources:
            raise ValueError("available_resources must describe the allowed resource scope")
        resources.setdefault("project_root", project_root)
        question = str(arguments.get("research_question") or "")
        explicit_preview = preview_only(question)
        request = AutonomousResearchRequest(
            research_question=question,
            characterization=arguments.get("characterization") or "",
            materials=[str(item) for item in arguments.get("materials") or []],
            available_resources=resources,
            execute_requested=arguments.get("execute") is True and not explicit_preview,
            recipe_id=recipe_id,
            recipe_inputs=recipe_inputs,
            planning_context={
                "objective_ref": arguments["_objective"]["objective_ref"],
                "goal_revision": arguments["_objective"]["goal_revision"],
                "scope_sha256": hashlib.sha256(
                    json.dumps(
                        arguments["_objective"]["scope_manifest"],
                        sort_keys=True,
                        ensure_ascii=False,
                    ).encode()
                ).hexdigest(),
                **({"branch_ref": arguments["branch_ref"]} if arguments.get("branch_ref") else {}),
            },
            steps=[
                AutonomousToolStep.model_validate(step) for step in arguments.get("steps") or []
            ],
        )
    except (ValueError, TypeError) as exc:
        return {
            **_research_blocked("invalid_research_orchestration_request"),
            "details": {"message": str(exc)},
        }
    try:
        plan = build_autonomous_research_plan(request, recipe_registry=recipe_registry)
    except (ValueError, TypeError) as exc:
        return _research_blocked(str(exc))
    try:
        analysis_preview = _local_molecular_preview(request, plan) or _cantera_branch_preview(request, plan)
    except (ValueError, OSError):
        return _research_blocked("local_scan_log_unreadable" if {"scan_minimum", "scan_barrier", "scan_ts_candidate"}.intersection(plan.research_task_kinds)
                                 else "local_ir_log_unreadable")
    graph_issue = analysis_preview if (analysis_preview or {}).get("graph_check", {}).get("issues") else None
    if graph_issue:
        analysis_preview = None
    if analysis_preview:
        from chem_compute_campaign.autonomous_models import AutonomousPlanningStep

        # Separate identity from any saved general research plan. This is
        # a handoff to the agent, not authority to dispatch or resume a tool.
        if "comparison_request" in analysis_preview:
            engine = "cantera"
            identity = json.dumps(analysis_preview, sort_keys=True, ensure_ascii=False)
            plan = plan.model_copy(update={"normalized_question": request.research_question,
                                           "research_task_kind": "cantera_condition_comparison",
                                           "research_task_kinds": ["cantera_condition_comparison"]})
        elif "candidate_preview" in analysis_preview:
            engine = "structure"
            identity = json.dumps(analysis_preview, sort_keys=True, ensure_ascii=False)
        elif "workload_request" in analysis_preview:
            engine = analysis_preview["workload_request"]["engine"]
            identity = json.dumps(analysis_preview, sort_keys=True, ensure_ascii=False)
        elif "independent_sources" in analysis_preview:
            # A previously missing log can arrive without the path list changing.
            engine = "batch"
            identity = json.dumps(analysis_preview, sort_keys=True, ensure_ascii=False)
        else:
            engine = analysis_preview["import_request"]["engine"]
            identity = engine
        if (plan.research_task_kinds == ["ambiguous"]
                and ("path_sources" in analysis_preview or "path_request" in analysis_preview)):
            plan = plan.model_copy(update={"research_task_kind": "transition_state_irc",
                                            "research_task_kinds": ["transition_state_irc"]})
        if analysis_preview.get("isotope_skill") or analysis_preview.get("ir_coverage_review"):
            plan = plan.model_copy(update={"research_task_kind": "spectroscopy",
                                           "research_task_kinds": ["spectroscopy"]})
        if analysis_preview.get("archived_energy_inventory"):
            plan = plan.model_copy(update={"research_task_kind": "quantum_output_analysis",
                                           "research_task_kinds": ["quantum_output_analysis"],
                                           "normalized_question": "Inspect archived conformer energies and missing receipts."})
        if analysis_preview.get("fixed_geometry_inventory") and plan.research_task_kinds == ["ambiguous"]:
            plan = plan.model_copy(update={"research_task_kind": "conformer_reuse",
                                            "research_task_kinds": ["conformer_reuse"]})
        review = ("branch-comparison" if engine == "cantera" else
                  "fixed-geometry" if "fixed_geometry_review" in plan.research_task_kinds else
                  "conformer-screening" if "candidate_preview" in analysis_preview else
                  "conformer-reuse" if "conformer_reuse" in plan.research_task_kinds else
                  "irc-endpoints" if "path_sources" in analysis_preview or "path_request" in analysis_preview else
                  "imaginary-mode" if analysis_preview.get("summary_request", {}).get("parameters", {}).get("imaginary_review") else
                  "output-inventory" if analysis_preview.get("inventory_only") or analysis_preview.get("archived_energy_inventory") else
                  "stability" if "summary_request" in analysis_preview else
                  "scan-ts-candidate" if "scan_ts_candidate" in plan.research_task_kinds else
                  "scan-barrier" if "scan_barrier" in plan.research_task_kinds else
                  "peak-inventory" if analysis_preview.get("spectrum_kind_confirmed") is False else
                  "scan-minimum" if "trajectory_template" in analysis_preview else "ir")
        digest = hashlib.sha256((plan.plan_id + f":{identity}-{review}-preview").encode()).hexdigest()[:24]
        plan = plan.model_copy(update={
            "plan_id": "research-plan." + digest,
            "planning_status": "ready", "needs_information": [], "clarification_requests": [],
            "candidate_methods": [], "route_candidates": [],
            "automatic_boundary": "Read-only analysis handoff; no project execution.",
            "planning_steps": [AutonomousPlanningStep(
                step_id=f"local-{engine}-{review}", stage_kind="route_selection", label=analysis_preview["next_action"],
            )],
        })
    plan_payload = plan.model_dump(mode="json")
    if analysis_preview:
        plan_payload["analysis_handoff"] = analysis_preview
    objective = arguments["_objective"]
    # Scope changes create plan lineage, never rewrite a historical execution.
    continuity = {
        "objective_ref": objective["objective_ref"],
        "goal_revision": objective["goal_revision"],
        "scope_manifest": objective["scope_manifest"],
    }
    plan_payload["planning_context"] = request.planning_context
    plan_payload.update(continuity)
    plan_payload["uncovered_scope"] = objective["scope_manifest"].get("uncovered_scope", [])
    plan_payload["blocking_unknowns"] = objective["scope_manifest"].get("blocking_unknowns", [])
    if execution_backend == "queue":
        # Backend belongs to plan identity: a queued execution cannot reuse a
        # historical direct receipt or change execution paths on continuation.
        plan_payload["execution_backend"] = "queue"
        plan_payload["plan_id"] = (
            "research-plan." + hashlib.sha256((plan.plan_id + ":queue").encode()).hexdigest()[:24]
        )
        plan = plan.model_copy(update={"plan_id": plan_payload["plan_id"]})
    store = ResearchPlanStore(project_root)
    saved_plan = store.read(plan_payload["plan_id"])
    # A held workflow still describes creation for the preview. Even
    # invoking its adapter could register it in the project.
    workflow_preview = (
        not request.steps and not recipe_id and len(plan.steps) == 1
        and plan.steps[0].tool_name == "chem_compute_project_workflow"
        and plan.steps[0].arguments.get("execute") is False
    )
    execute = (request.execute_requested and not analysis_preview and not workflow_preview
               and not plan.blockers and not plan.needs_information)
    preserve_history = saved_plan and not execute and (
        saved_plan.get("latest_receipt") or (saved_plan.get("steps") and not plan.steps)
    )
    if preserve_history and (
        explicit_preview
        or "read_only_request_excludes_execution" in plan.needs_information
        or "vasp_workflow_stage_conflict" in plan.needs_information
        or (workflow_preview and launch_restricted(question, plan.steps))
    ):
        # Logical IDs omit execute. A newly recognized restriction must not
        # return an old executable plan as the persisted preview or erase its
        # receipt. Derive one stable, non-executing child for that parent.
        digest = hashlib.sha256((plan.plan_id + ":restricted-preview").encode()).hexdigest()[:24]
        plan_payload.update(parent_plan_id=plan.plan_id, plan_id="research-plan." + digest)
        plan = plan.model_copy(update={"plan_id": plan_payload["plan_id"]})
    elif saved_plan and saved_plan.get("parent_plan_id"):
        plan_payload["parent_plan_id"] = saved_plan["parent_plan_id"]
    elif not saved_plan:
        branch_ref = arguments.get("branch_ref")
        if branch_ref:
            for candidate_id in reversed(objective.get("plan_refs", [])):
                candidate = store.read(candidate_id)
                if candidate and (candidate.get("planning_context") or {}).get("branch_ref") == branch_ref:
                    plan_payload["parent_plan_id"] = candidate_id
                    break
        elif objective.get("active_plan_id"):
            plan_payload["parent_plan_id"] = objective["active_plan_id"]
    if request.recipe_id is None:
        plan_payload.pop("recipe_id", None)
        plan_payload.pop("recipe_inputs", None)
    preview_fields = {
        "execution_skipped_reason": "analysis_handoff", "analysis_handoff": analysis_preview,
        "next_action": analysis_preview["next_action"],
    } if analysis_preview else graph_issue or {}
    if (not preview_fields and plan.research_task_kinds == ["molecular_minimum_review"]
            and "分子式" in question and "smiles" not in question.casefold()
            and "materials_or_structure_source" in plan.needs_information
            and not plan.blockers and not plan.steps and not request.recipe_id
            and not resources.keys() - {"project_root", "workspace_root", "backend"}
            and resources.get("backend", "local") == "local"):
        preview_fields["next_action"] = (
            "分子式不能唯一确定结构。若已给明确化学名,先核实连接关系及目标键,将确认的单分子 SMILES "
            "填入 available_resources.smiles 并沿用原问题,无需先写结构文件。仍有异构体歧义时先确认结构。"
            "已有优化与振动结果先核实来源和条件;未确认振动模式前不能给出峰位。"
        )
    try:
        _research_validate_step_scope(plan.steps, project_root)
    except (ValueError, OSError, TypeError) as exc:
        return _research_blocked(str(exc), plan=plan_payload)
    if not execute and request.recipe_id is not None:
        preview = orchestrate_autonomous_research(
            request.model_copy(update={"execute_requested": False}),
            lambda *_: (_ for _ in ()).throw(AssertionError("preview dispatched an adapter")),
            plan_id=plan.plan_id,
            recipe_registry=recipe_registry,
        )
        if preview.workflow_plan is not None:
            preview_fields = {
                "workflow_plan": preview.workflow_plan.model_dump(mode="json"),
                "stage_receipts": [item.model_dump(mode="json") for item in preview.stage_receipts],
            }
    try:
        if not execute:
            store.write(plan_payload)
            if (not saved_plan or objective.get("active_plan_id") != plan.plan_id
                    or plan.plan_id not in objective.get("plan_refs", [])):
                store.bind_plan(objective["objective_ref"], plan.plan_id)
            persistence = {"status": "saved", "recoverable": True}
        else:
            with store.execution_lock(plan.plan_id):
                store.write(plan_payload)
                saved = store.read(plan.plan_id)
                if saved is None:
                    raise ValueError("research_plan_missing")
                latest = saved.get("latest_receipt")
                reuse_screening = False
                execution_request = request.model_copy(update={"steps": plan.steps})
                reused_analyses: tuple[AutonomousStepResult, ...] = ()
                if ((request.steps or "local_outputs" in resources) and not recipe_id and execution_backend != "queue"
                        and len(plan.steps) > 1 and all(_local_analysis(step) for step in plan.steps)
                        and (not latest or latest.get("status") in {"completed", "partial_failed", "blocked", "failed"})):
                    plan_payload, saved, reused_analyses = _reopen_local_batch(
                        store, plan_payload, saved, plan.steps, objective.get("active_plan_id"),
                        require_task_pins=not request.steps,
                    )
                    latest = saved.get("latest_receipt")
                if latest and not recipe_id and len(plan.steps) == 1:
                    step = plan.steps[0]
                    if step.tool_name == "chem_compute_project_status" or (
                        step.tool_name in {"chem_compute_project_prepare", "chem_compute_project_recover"}
                        and step.arguments.get("execute") is False
                    ):
                        # A live observation or input preview has no submission to replay.
                        latest = None
                    elif (not request.steps and step.step_id == "ml_dft_prescreen"
                          and step.tool_name == "chem_compute_project_structure_screen"
                          and latest.get("status") == "needs_information"):
                        from datetime import UTC, datetime

                        # An expired screening preview cannot enter the candidate lifecycle.
                        try:
                            saved_result = latest["completed_steps"][0]["result"]
                            expires_at = datetime.fromisoformat(saved_result["dft_handoff"]["expires_at"])
                        except (IndexError, KeyError, TypeError, ValueError):
                            return _research_blocked("ml_dft_selection_unverified", plan=plan_payload)
                        reuse_screening = expires_at.tzinfo is not None and expires_at > datetime.now(UTC)
                        if not reuse_screening:
                            latest = None
                    elif (
                        step.tool_name == "chem_compute_project_analyze"
                        and step.arguments.get("backend") == "local"
                        and step.arguments.get("engine") in {"gaussian", "orca", "vasp"}
                        and (not request.steps or step.arguments.get(
                            "vasp_output_dir" if step.arguments["engine"] == "vasp" else "log_path"
                        ))
                    ):
                        try:
                            identity = _research_local_output_identity(step.arguments, store.project_root)
                        except (ValueError, OSError) as exc:
                            return _research_blocked(
                                str(exc) if isinstance(exc, ValueError) else "analysis_source_unavailable",
                                plan=plan_payload,
                            )
                        engine = step.arguments["engine"]
                        if not _same_analysis(latest, identity, engine):
                            # The original plan lock also serializes these content-specific reads.
                            digest = hashlib.sha256(json.dumps(
                                [plan.plan_id, identity], sort_keys=True
                            ).encode()).hexdigest()[:24]
                            child_id = "research-plan." + digest
                            plan_payload = {
                                **plan_payload, "plan_id": child_id, "parent_plan_id": plan.plan_id,
                            }
                            store.write(plan_payload)
                            saved = store.read(child_id)
                            if saved is None:
                                raise ValueError("research_plan_missing")
                            latest = saved.get("latest_receipt")
                            if latest and not _same_analysis(latest, identity, engine):
                                latest = None
                # Only bind the resolved revision. A cache hit or an unavailable
                # input must not roll the active analysis back to its parent.
                if (not latest or objective.get("active_plan_id") != plan_payload["plan_id"]
                        or plan_payload["plan_id"] not in objective.get("plan_refs", [])):
                    store.bind_plan(objective["objective_ref"], plan_payload["plan_id"])
                if latest:
                    if reuse_screening:
                        return {**latest, "plan": _research_plan_view(saved), "screening_reused": True,
                                "side_effects_executed": False}
                    if latest.get("status") in {"waiting", "completed", "partial_failed"}:
                        return {
                            **latest,
                            **({"reused_analysis_steps": [r.step_id for r in reused_analyses]}
                               if reused_analyses else {}),
                            "plan": _research_plan_view(saved),
                            "side_effects_executed": False,
                            "plan_persistence": {"status": "saved", "recoverable": True},
                        }
                    return {
                        **_research_blocked(
                            "research_execution_requires_reconciliation", plan=plan_payload
                        ),
                        "plan_id": plan.plan_id,
                        "plan_persistence": {"status": "saved", "recoverable": True},
                    }
                return _run_persisted_research(
                    store, plan_payload, execution_request, dispatch_limit=dispatch_limit,
                    reused_analyses=reused_analyses,
                )
    except (ValueError, OSError, TypeError) as exc:
        persistence = _research_persistence_error(exc)
        if execute:
            return {
                **_research_blocked(
                    str(exc) if isinstance(exc, ValueError) else "research_plan_persistence_failed",
                    plan=plan_payload,
                ),
                "plan_persistence": persistence,
            }
    if plan.blockers:
        status = "blocked"
    elif plan.needs_information and request.execute_requested:
        status = "needs_information"
    else:
        status = "planned"
    return {
        **_research_nonexecution_metadata(
            plan_payload, execute_requested=request.execute_requested
        ),
        "status": status,
        "plan": plan_payload,
        "blockers": plan.blockers,
        "information_requests": plan.needs_information,
        "plan_persistence": persistence,
        "side_effects_executed": False,
        **preview_fields,
    }


def _same_analysis(receipt: JsonDict, identity: JsonDict, engine: str) -> bool:
    steps = receipt.get("completed_steps") or []
    if (receipt.get("status") != "completed" or len(steps) != 1
            or steps[0].get("tool_name") != "chem_compute_project_analyze"):
        return False
    return _matches_source(steps[0], identity, engine)


def _matches_source(record: JsonDict, identity: JsonDict, engine: str) -> bool:
    result = record.get("result") or {}
    if result.get("engine") != engine or result.get("output_identity") != identity:
        return False
    if engine == "orca":
        from chem_compute_orca.scientific_reader import VERSION

        return bool(result.get("parser_contract") == VERSION)
    return True


def _local_analysis(step: AutonomousToolStep) -> bool:
    args = step.arguments
    engine = args.get("engine")
    return bool(
        step.tool_name == "chem_compute_project_analyze" and step.stage_kind in {"analyze", "operation"}
        and args.get("backend") == "local" and args.get("execute") is True
        and engine in {"gaussian", "orca", "vasp"}
        and args.get("vasp_output_dir" if engine == "vasp" else "log_path")
    )


def _reopen_local_batch(
    store: ResearchPlanStore, plan: JsonDict, saved: JsonDict,
    steps: list[AutonomousToolStep], active_id: str | None, *, require_task_pins: bool = False,
) -> tuple[JsonDict, JsonDict, tuple[AutonomousStepResult, ...]]:
    """Revalidate parser inputs under the original plan lock, never replay job tools."""
    from chem_compute_campaign.autonomous_orchestration import (
        AutonomousStepResult,
        _step_succeeded,
        _topological_order,
    )

    # A new local list can extend a prior batch, including after a saved preview.
    # Only reuse the direct parent in this scientific scope, never a name match
    # from a different branch or an older ancestor of a failed/cancelled run.
    inherited = None
    if not saved.get("latest_receipt"):
        parent_id = plan.get("parent_plan_id")
        try:
            inherited = store.read(parent_id) if parent_id else None
        except (ValueError, OSError):
            # An unreadable optional cache must not block a fresh local analysis.
            return plan, saved, ()
        if (not inherited or inherited.get("recipe_id") or inherited.get("execution_backend") == "queue"
                or (inherited.get("latest_receipt") or {}).get("status") not in {"completed", "partial_failed"}
                or inherited.get("planning_context") != plan["planning_context"]
                or inherited.get("resource_scope") != plan["resource_scope"]
                or inherited.get("execution_context_redacted")):
            return plan, saved, ()

    ordered = _topological_order(steps)
    identities: JsonDict = {}
    contracts = {}
    definitions = {row["step_id"]: row for row in inherited["steps"]} if inherited else {}
    for step in ordered:
        if inherited and definitions.get(step.step_id) != step.model_dump(mode="json"):
            continue
        if step.arguments["engine"] == "orca":
            from chem_compute_orca.scientific_reader import VERSION

            contracts["orca"] = VERSION
        try:
            identities[step.step_id] = _research_local_output_identity(step.arguments, store.project_root)
        except (ValueError, OSError):
            # Leave this branch to the scoped parser; unrelated outputs remain usable.
            identities[step.step_id] = None

    # Restoring old bytes can match a historical parser receipt while its
    # task still points at a later revision. Refresh only the stale binding.
    current = {}
    if require_task_pins:
        from chem_compute_ops.project_application import ProjectApplication

        project = ProjectApplication(store.project_root)
        current = {
            step.step_id: (project.task(step.arguments["task_id"]) or {}).get("analysis_id")
            for step in ordered
        }

    def reusable(source: JsonDict) -> tuple[AutonomousStepResult, ...]:
        receipt = source.get("latest_receipt") or {}
        records = {r["step_id"]: r for r in receipt.get("completed_steps", [])}
        valid: dict[str, AutonomousStepResult] = {}
        for step in ordered:
            key = step.step_id
            record = records.get(key)
            if (record and record["tool_name"] == step.tool_name and identities.get(key)
                    and all(parent in valid for parent in step.depends_on + step.after_terminal)
                    and _matches_source(record, identities[key], step.arguments["engine"])):
                parsed = AutonomousStepResult.model_validate(record)
                if require_task_pins and (not current[key] or current[key] != parsed.result.get("analysis_id")):
                    continue
                if _step_succeeded(step, parsed):
                    valid[key] = parsed
        return tuple(valid.values())

    if inherited:
        return plan, saved, reusable(inherited)
    prior = reusable(saved)
    receipt = saved["latest_receipt"]
    missing = {key for key in receipt.get("failed_steps", []) if identities.get(key) is None}
    if (receipt["status"] in {"completed", "partial_failed"}
            and len(prior) + len(missing) + len(receipt.get("skipped_steps", [])) == len(ordered)):
        return plan, saved, prior
    parent = plan["plan_id"]
    digest = hashlib.sha256(json.dumps([parent, identities, contracts], sort_keys=True).encode())
    while True:
        child = {**plan, "parent_plan_id": parent, "plan_id": "research-plan." + digest.hexdigest()[:24]}
        store.write(child)
        revision = store.read(child["plan_id"])
        if revision is None:
            raise ValueError("research_plan_missing")
        existing = revision.get("latest_receipt")
        if not existing:
            break
        if existing.get("status") not in {"completed", "partial_failed"}:
            return child, revision, ()
        expected = len(ordered) - len(existing["failed_steps"]) - len(existing["skipped_steps"])
        matched = reusable(revision)
        if len(matched) == expected:
            return child, revision, matched
        # A replacement between fingerprinting and parsing can leave an unrelated
        # result under this key. Keep it as history and address the next revision.
        digest.update(child["plan_id"].encode())
    # The active sibling can contain a repaired branch absent from the original receipt.
    if active_id and active_id != parent:
        active = store.read(active_id)
        if (active and active.get("parent_plan_id") == parent and active["steps"] == saved["steps"]
                and (active.get("latest_receipt") or {}).get("status")
                in {"completed", "partial_failed", "failed", "blocked"}):
            prior = reusable(active)
    return child, revision, prior


def chem_compute_research_replan(arguments: JsonDict) -> JsonDict:
    """Safely replan a saved information-gap plan without dispatching tools."""

    from chem_compute_campaign.autonomous_orchestration import (
        AutonomousResearchPlan,
        replan_autonomous_research,
    )
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    try:
        project_root = _research_project_root(arguments)
        parent_plan_id = str(arguments.get("parent_plan_id") or "")
        if not parent_plan_id:
            raise ValueError("research_plan_parent_identity_missing")
        if arguments.get("execute") is True:
            return _research_blocked("clarification_replan_execution_not_supported")
        raw_answers = arguments.get("answers")
        if not isinstance(raw_answers, list):
            raise ValueError("clarification_answers_must_be_a_list")
        store = ResearchPlanStore(project_root)
        with store.execution_lock(parent_plan_id):
            parent_record = store.read(parent_plan_id)
            if parent_record is None:
                return _research_blocked("research_plan_missing")
            if revision := _revised_research_scope(store, parent_record, require_same_goal=True):
                return revision
            parent_payload = _research_plan_view(parent_record)
            parent = AutonomousResearchPlan.model_validate(parent_payload)
            child = replan_autonomous_research(parent, raw_answers)
            child_payload = child.model_dump(mode="json")
            if parent_record.get("objective_ref"):
                # Keep the revision we checked. Do not attach old answers to
                # a newer goal if a concurrent update arrives during planning.
                child_payload.update(
                    {
                        "objective_ref": parent_record["objective_ref"],
                        "goal_revision": parent_record["goal_revision"],
                        "scope_manifest": parent_record["scope_manifest"],
                        "uncovered_scope": parent_record["scope_manifest"].get("uncovered_scope", []),
                    }
                )
            _research_validate_step_scope(child.steps, project_root)
            store.write(child_payload)
            if child_payload.get("objective_ref"):
                store.bind_plan(child_payload["objective_ref"], child.plan_id)
            saved = store.read(child.plan_id)
            if saved is None:
                raise ValueError("research_replan_persistence_missing")
            saved_payload = _research_plan_view(saved)
            return {
                **_research_nonexecution_metadata(saved_payload, execute_requested=False),
                "status": ("needs_information" if child.needs_information else "planned"),
                "plan": saved_payload,
                "parent_plan_id": parent.plan_id,
                "information_requests": list(child.needs_information),
                "clarification_requests": list(saved_payload.get("clarification_requests") or []),
                "plan_persistence": {"status": "saved", "recoverable": True},
                "side_effects_executed": False,
            }
    except (ValueError, TypeError, OSError) as exc:
        return {
            **_research_blocked(
                str(exc) if isinstance(exc, ValueError) else "research_replan_failed"
            ),
            "plan_persistence": _research_persistence_error(exc),
            "side_effects_executed": False,
        }


def chem_compute_research_list_plans(arguments: JsonDict) -> JsonDict:
    """Discover persisted plan identities without entering the execution path."""
    from chem_compute_ops.research_plan_store import (
        ResearchPlanStore,
        ResearchPlanStoreError,
        objective_card,
        prior_task_scope,
    )

    try:
        project_root = _research_project_root(arguments)
        status = arguments.get("status")
        if status is not None and not isinstance(status, str):
            raise ValueError("research_plan_status_invalid")
        limit = arguments.get("limit", 50)
        store = ResearchPlanStore(project_root)
        result = store.list_summaries(
            status=status, limit=limit, objective_ref=arguments.get("objective_ref"),
            cursor=arguments.get("cursor"), include_details=True,
        )
        objective_ref = arguments.get("objective_ref")
        objectives = [result["objective"]] if objective_ref else store.list_objectives()
        result["objectives"] = [
            objective_card(item, project_root=store.project_root) for item in objectives
        ]
        if objective_ref:
            from chem_compute_ops.project_authorization import (
                AuthorizationTicketRootPolicyError,
                project_authorization_scope,
            )
            from chem_compute_ops.project_task_store import (
                read_task_authority_scope,
                task_recovery_card,
            )

            try:
                with project_authorization_scope(str(store.project_root), read_only=True):
                    entries = read_task_authority_scope({"project_root": str(store.project_root)}, read_only=True)
                    result["tasks"] = []
                    for entry in entries:
                        if entry["payload"].get("objective_ref") != objective_ref:
                            continue
                        record = entry["payload"].get("record") or entry["payload"]
                        card = task_recovery_card(record, objective=result["objective"])
                        prior = prior_task_scope(result["objective"], record)
                        if prior is not None:
                            card["previous_scope_index"] = prior
                        result["tasks"].append(card)
                result["task_lookup_status"] = "ok"
            except AuthorizationTicketRootPolicyError as exc:
                if exc.code not in {"evidence_root_missing", "evidence_root_not_configured"}:
                    raise
                result["tasks"] = []
                result["task_lookup_status"] = "execution_store_unavailable"
            except PermissionError:
                result["tasks"] = []
                result["task_lookup_status"] = "execution_store_access_denied"
            except (ValueError, OSError):
                # Goal discovery also works before an execution evidence root exists.
                result["tasks"] = []
                result["task_lookup_status"] = "execution_store_unavailable"
    except (ResearchPlanStoreError, ValueError, OSError, TypeError) as exc:
        reason = (
            str(exc)
            if isinstance(exc, (ResearchPlanStoreError, ValueError))
            else "research_plan_list_failed"
        )
        return {
            **_research_blocked(reason),
            "side_effects_executed": False,
            "plans": [],
        }
    waiting = sum(1 for plan in result["plans"] if plan["status"] == "waiting")
    next_action = (
        "只读查看请用 waiting 计划的 plan_id 和 resume_token 调用 chem_compute_research_continue 并显式传 execute=false。"
        "先观察已有作业 (observe_existing_jobs)。提交不确定时先 reconcile。禁止重复提交。"
        if waiting
        else "observe_existing_jobs: 先观察已有任务和不确定提交; 没有可直接继续的 waiting 计划时读取完整目标与计划。"
    )
    if objective_ref and result["objectives"][0].get("revised_pending_branches"):
        next_action = result["objectives"][0]["next_action"] + (" " + next_action if waiting else "")
    return {
        "status": "ok",
        **result,
        "filters": {"status": status or "all", "limit": limit},
        "next_action": next_action,
        "side_effects_executed": False,
        "can_promote_to_success": False,
        "publication_ready": False,
    }


def _historical_continuation(
    plan: JsonDict, store: ResearchPlanStore, token: str, *, read_only: bool,
) -> JsonDict | None:
    """A synchronized receipt is readable, but its task names are not local bindings."""
    try:
        _research_project_root({
            "project_root": str(store.project_root), "available_resources": plan.get("resource_scope") or {},
        })
        for step in plan.get("steps") or []:
            if isinstance(step, dict):
                _research_validate_arguments_scope(step.get("arguments") or {}, store.project_root)
        return None
    except (ValueError, OSError):
        pass
    latest = plan.get("latest_receipt") or {}
    if not token or not isinstance(latest, dict) or (token != latest.get("resume_token") and not (
        plan.get("execution_backend") == "queue" and token == latest.get("continuation_request_ref")
    )):
        return _research_blocked("research_resume_token_invalid", plan=_research_plan_view(plan))
    reason = "research_project_root_conflict"
    if read_only:
        result = {
            **latest,
            "plan": _research_plan_view(plan),
            "side_effects_executed": False,
            "execution_skipped_reason": reason,
            "next_action_handoffs": [],
        }
        result.pop("next_call", None)
    else:
        result = _research_blocked(reason, plan=_research_plan_view(plan))
    return {
        **result,
        "historical_read_only": True,
        "plan_persistence": {"status": "saved", "recoverable": True},
        "next_action": "当前目录与计划记录的项目根不一致。这里只能查看历史回执, "
                       "请在原项目核对任务和回收文件后再接续, 不要按同名任务重提。",
    }


def chem_compute_research_continue(arguments: JsonDict, *, observe_only: bool = False) -> JsonDict:
    from chem_compute_campaign.autonomous_orchestration import (
        AutonomousResearchRequest,
        AutonomousRunReceipt,
        AutonomousToolStep,
        continue_autonomous_research,
    )
    from chem_compute_campaign.research_goal_classification import research_execution_conflict
    from chem_compute_campaign.workflow_recipe_registry import (
        get_default_workflow_recipe_registry,
        validate_recipe_inputs,
    )
    from chem_compute_ops.research_plan_store import ResearchPlanStore

    try:
        project_root = _research_project_root(arguments)
        store = ResearchPlanStore(project_root)
        plan_id = str(arguments.get("plan_id") or "")
        supplied_token = str(arguments.get("resume_token") or "")
        # Reading an atomic snapshot must not create execution locks, including
        # for missing plans. Direct continuations historically default to run;
        # queued continuations require explicit execute=true.
        snapshot = store.read(plan_id)
        read_only = arguments.get("execute") is False or (
            arguments.get("execute") is None and (not snapshot or snapshot.get("execution_backend") == "queue")
        )
        if snapshot and (history := _historical_continuation(
            snapshot, store, supplied_token, read_only=read_only,
        )):
            return history
        with nullcontext() if read_only else store.execution_lock(plan_id):
            plan = snapshot if read_only else store.read(plan_id)
            if plan is None:
                return _research_blocked("research_plan_missing")
            if not read_only and plan != snapshot and (history := _historical_continuation(
                plan, store, supplied_token, read_only=False,
            )):
                return history
            latest = plan.get("latest_receipt")
            if plan.get("execution_backend") == "queue":
                if not supplied_token or not isinstance(latest, dict):
                    return _research_blocked(
                        "research_resume_token_invalid", plan=_research_plan_view(plan)
                    )
                if supplied_token == latest.get("continuation_request_ref"):
                    return {
                        **latest,
                        "side_effects_executed": False,
                        "plan": _research_plan_view(plan),
                    }
                if supplied_token != latest.get("resume_token"):
                    return _research_blocked(
                        "research_resume_token_invalid", plan=_research_plan_view(plan)
                    )
                if arguments.get("execute") is not True:
                    return {
                        **latest,
                        "plan": _research_plan_view(plan),
                        "side_effects_executed": False,
                    }
                if not observe_only and (conflict := research_execution_conflict(str(plan.get("research_question") or ""))):
                    return _research_blocked(conflict, plan=_research_plan_view(plan))
                return _run_queued_research(
                    store,
                    plan,
                    dispatch_limit=arguments.get("dispatch_limit", 1),
                    consumed_token=supplied_token,
                    observe_only=observe_only,
                )
            if (
                not supplied_token
                or not isinstance(latest, dict)
                or latest.get("resume_token") != supplied_token
            ):
                return _research_blocked(
                    "research_resume_token_invalid", plan=_research_plan_view(plan)
                )
            previous = AutonomousRunReceipt.model_validate(latest)
            steps = [AutonomousToolStep.model_validate(step) for step in plan.get("steps") or []]
            _research_validate_step_scope(steps, project_root)
            recipe_id = plan.get("recipe_id")
            recipe_registry = get_default_workflow_recipe_registry()
            recipe_inputs = plan.get("recipe_inputs") or {}
            if not isinstance(recipe_inputs, dict):
                return _research_blocked("workflow_recipe_inputs_invalid")
            if recipe_id is not None:
                if not isinstance(recipe_id, str):
                    return _research_blocked("workflow_recipe_not_registered")
                recipe = recipe_registry.recipe(recipe_id, mode="execute", inputs=recipe_inputs)
                validate_recipe_inputs(recipe, recipe_inputs)
            request = AutonomousResearchRequest(
                research_question=str(
                    plan.get("research_question")
                    or plan.get("normalized_question")
                    or "Continue research plan"
                ),
                available_resources=dict(plan.get("resource_scope") or {}),
                steps=[] if recipe_id is not None else steps,
                execute_requested=False,
                recipe_id=recipe_id,
                recipe_inputs=recipe_inputs,
                planning_context=plan.get("planning_context") or {},
            )
            if recipe_id is not None:
                request = request.model_copy(update={"steps": steps})
            # Validate the full waiting receipt without performing an observation.
            checked = continue_autonomous_research(
                request,
                previous,
                lambda *_: {},
                recipe_registry=recipe_registry,
            )
            if checked.status != "waiting":
                checked_payload = checked.model_dump(mode="json")
                return {
                    **checked_payload,
                    **_research_blocked(
                        "research_receipt_not_resumable",
                        plan=_research_plan_view(plan),
                        receipt=checked_payload,
                    ),
                    "side_effects_executed": False,
                }
            if read_only or observe_only:
                return {
                    **checked.model_dump(mode="json"),
                    "plan": _research_plan_view(plan),
                    "side_effects_executed": False,
                    "plan_persistence": {"status": "saved", "recoverable": True},
                }
            # Check legacy intent before replacing the last waiting receipt
            # with an executing marker. A rejected continuation is not a run.
            if conflict := research_execution_conflict(
                request.research_question, steps=steps if recipe_id is None else None,
            ):
                return _research_blocked(conflict, plan=_research_plan_view(plan))
            waiting_ids = previous.waiting_stages or (
                [previous.current_stage] if previous.current_stage else []
            )
            finished_ids = {step.step_id for step in previous.completed_steps} - set(waiting_ids)
            pending_steps = [step for step in steps if step.step_id not in finished_ids]
            redacted_ids = plan.get("redacted_step_ids")
            if (
                (not isinstance(redacted_ids, list) and plan.get("execution_context_redacted"))
                or any(step.step_id in (redacted_ids or []) for step in pending_steps)
                or _research_contains_redacted([step.arguments for step in pending_steps])
            ):
                return _research_blocked(
                    "research_execution_context_redacted", plan=_research_plan_view(plan)
                )
            request = request.model_copy(update={"execute_requested": True})
            return _run_persisted_research(store, plan, request, previous=previous)
    except (ValueError, OSError, TypeError) as exc:
        return {
            **_research_blocked(
                str(exc) if isinstance(exc, ValueError) else "research_plan_persistence_failed"
            ),
            "plan_persistence": _research_persistence_error(exc),
        }
