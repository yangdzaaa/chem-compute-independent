"""Classify existing research goals without generating or executing routes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chem_compute_campaign.autonomous_models import AutonomousToolStep


@dataclass(frozen=True)
class _GoalClassification:
    research_task_kind: str
    normalized_question: str
    target_system: Mapping[str, object]
    target_properties: list[str]


def _positive_goal(text: str) -> str:
    """Remove excluded methods only. Preserve the user's positive request in the same clause."""
    return re.sub(
        r"(?:不要|不用|无需|不需要|不再|不必|禁止|不做|不跑|不算|不使用|不读取?|不画|排除|"
        r"\b(?:without|no|exclude|do not|don't)\b)\s*"
        r"(?:(?:再|重新)?(?:跑|算|做|计算|进行|运行|使用|提交|读取?|绘制|画|分析)|"
        r"(?:running|using|run|use|read|plot|calculating|calculate|computing|compute)\s+)?\s*"
        r"(?:ci[- ]?neb|neb|gaussian|orca|vasp|gromacs|扩散(?:势垒)?|单点(?:能)?|(?:振动)?频率|吸附能|选择性|"
        r"(?:vibrational\s+)?frequenc(?:y|ies)|"
        r"selectivity|doscar|vasprun\.xml|pdos|投影态密度|分波态密度)"
        r"(?![a-z0-9_])", " ", text.casefold(),
    )


# Match the governed action, not a negation somewhere else in the request.
# Keep the modifier windows bounded and never span unrelated clauses.
_ZH_STOP = r"(?:不要|不需要|不允许|不必|不再|无需|不用|(?<![分特识])别|勿|禁止|不得|不能|不|暂缓|暂且不|推迟|暂停)"
_ZH_MODIFIERS = r"(?:\s*(?:再|重新|再次|重复|去|自动|立即|直接|马上|实际|真正|真的|正式|擅自)){0,3}\s*"
_EN_STOP = r"\b(?:do\s+not|don['\u2019]t|never|without|no\s+need\s+to|hold\s+off\s+on)\s+"
_EN_MODIFIERS = r"(?:(?:actually|really|yet|automatically|immediately|directly|currently)\s+){0,3}"
_EXCLUDED_RUN = re.compile(
    rf"{_ZH_STOP}{_ZH_MODIFIERS}(?:启动|运行|执行|开展|进行|重启|续算|重跑|跑|重算|重做|计算|算)|"
    rf"{_EN_STOP}{_EN_MODIFIERS}(?:re)?"
    r"(?:run(?:ning)?|start(?:ing)?|launch(?:ing)?|simulat(?:e|ing)|resum(?:e|ing)|"
    r"execut(?:e|ing)|calculat(?:e|ing)|comput(?:e|ing))\b",
    re.I,
)

_EN_JOB = r"(?:jobs?|calculations?|workflows?|runs?)"
_EN_JOB_END = r"\b\s*(?=$|[.,;!\u3002\uff0c\uff1b\uff01]|for now\b|until\b|yet\b|before\b)"
_EN_LAUNCHED = r"(?:launched|started|submitted|run|executed|dispatched|queued)\b"
_EN_APPROVAL = r"(?:confirmation|approval|permission|authorization)"
_EN_ACTION = r"(?:submit(?:ting)?|start(?:ing)?|launch(?:ing)?|run(?:ning)?|execut(?:e|ing)|queu(?:e|ing))"
_EN_OBJECT = rf"(?:(?:my|the|a|this|these|any|new|all|those)\s+){{0,3}}(?:{_EN_JOB}|it|them|anything)"
_EN_WAIT = (
    rf"wait(?:ing)?\s+(?:for\s+(?:(?:my\s+)?{_EN_APPROVAL}|me\s+to\s+(?:confirm|approve))|"
    r"until\s+I\s+(?:confirm|approve))"
)
_ZH_APPROVAL = r"(?:我(?:的)?\s*)?(?:明确|核对)?(?:批准|确认|同意|许可|授权|审核|通知|看过)"
_ZH_ACTION = r"(?:提交|投递|派发|启动|运行|执行|开跑)"
_ZH_OBJECT = r"(?:(?:把|将)\s*(?:这些|这批|这个|该|所有|任何)?(?:任务|计算|作业|流程|它们?)\s*)?"
_ZH_LOCATION = r"(?:往|向|到|在)\s*(?:集群|队列|调度器|远端)(?:里|上)?\s*"
_LAUNCH_HOLD = re.compile(
    rf"{_ZH_STOP}{_ZH_MODIFIERS}(?:提交|投递|重投|派发|调度)|"
    rf"{_ZH_STOP}{_ZH_MODIFIERS}{_ZH_OBJECT}(?:(?:{_ZH_LOCATION})?{_ZH_ACTION}|(?:发|送|放){_ZH_LOCATION})|"
    rf"{_ZH_APPROVAL}(?:之后|以后|后)\s*(?:才(?:能|可|可以)?|再|方可)\s*{_ZH_ACTION}|"
    rf"{_EN_STOP}{_EN_MODIFIERS}(?:re)?(?:submit(?:ting)?|dispatch(?:ing)?|submission|queu(?:e|ing))\b|"
    rf"{_EN_STOP}{_EN_MODIFIERS}(?:send|put|place)\s+{_EN_OBJECT}\s+"
    r"(?:in|on|to|into)\s+(?:the\s+)?(?:cluster|queue|scheduler)\b|"
    rf"\b{_EN_ACTION}(?:\s+{_EN_OBJECT})?\s+(?:after|once)\s+(?:my\s+{_EN_APPROVAL}|I\s+(?:approve|confirm))\b|"
    rf"\bmy\s+{_EN_APPROVAL}\s+before\s+{_EN_ACTION}\b|"
    rf"{_EN_STOP}allow\s+(?:any\s+)?{_EN_JOB}\s+to\s+be\s+{_EN_LAUNCHED}|"
    r"\bno\s+(?:(?:new|actual|more|further)\s+)?(?:(?:job|calculation|workflow)\s+)?"
    r"(?:submissions?|execution|launch(?:es)?|running|reruns?)\b|"
    rf"\bno\s+(?:(?:new|more|further)\s+)?{_EN_JOB}{_EN_JOB_END}|"
    rf"\b(?:no\s+(?:(?:new|more|further)\s+)?{_EN_JOB}\s+"
    r"(?:(?:should|shall|must|may|can|will|are\s+to|is\s+to)\s+)?|"
    rf"{_EN_JOB}\s+(?:should|shall|must|may|can|will)\s+not\s+)"
    rf"{_EN_MODIFIERS}(?:be\s+{_EN_MODIFIERS}{_EN_LAUNCHED}|(?:run|start|launch){_EN_JOB_END})|"
    rf"(?:等(?:待)?|待|须经|未经)\s*{_ZH_APPROVAL}|"
    rf"(?<!已)经\s*{_ZH_APPROVAL}(?:之后|以后|后|再|才|方可)|"
    rf"\b(?:{_EN_WAIT}|only\s+(?:(?:start|run|submit|launch|execute)\s+)?"
    rf"(?:after|once)\s+(?:my\s+{_EN_APPROVAL}|I\s+(?:confirm|approve)))\b",
    re.I,
)


def _intent_scope(question: str) -> str:
    """An instruction not to wait or not to *just* preview is not a hold."""
    # Unicode word boundaries alone miss an English restriction pasted
    # immediately after Chinese text. Leave the stored question unchanged.
    question = re.sub(r"(?<=[\u3400-\u9fff])(?=[a-zA-Z])|(?<=[a-zA-Z])(?=[\u3400-\u9fff])", " ", question)
    return re.sub(
        rf"(?:无需|不用|不必|不要|别|不)\s*(?:再)?等(?:待)?{_ZH_APPROVAL}|"
        r"(?:不是|不要|别|不应)(?:只|仅)(?:做|看|给出)?(?:预览|计划|方案)|"
        r"\b(?:do\s+not|don['\u2019]t|no\s+need\s+to|without)\s+"
        rf"(?:{_EN_WAIT}|"
        r"(?:just|only)\s+(?:preview|show\s+the\s+plan))\b",
        " ", question, flags=re.I,
    )


def preview_only(question: str) -> bool:
    """An explicit preview limits execution even when reusing a saved resource scope."""
    return bool(re.search(
        r"(?:只|仅)(?:做|需|要|限|列出|给出|生成|保存|看|给我看看?)?(?:预览|计划|方案)|"
        r"预览(?:就好|就行|即可|便可)|"
        r"\b(?:(?:preview|plan)\s+only|(?:just|only)\s+(?:show\s+(?:the\s+)?plan|preview)|dry[- ]run)\b",
        _intent_scope(question), re.I,
    ))


_STAGE_EXCLUSION = re.compile(
    rf"(?:{_ZH_STOP}|跳过|略过|取消|省略){_ZH_MODIFIERS}"
    r"(?:做|算|跑|计算|进行|运行|执行|提交|启动)?\s*(?:结构|几何|振动)?\s*$|"
    rf"(?:{_EN_STOP}|\b(?:skip|omit|exclude|no)\s+){_EN_MODIFIERS}"
    r"(?:(?:the|a|an|performing|run|running|calculating|compute|calculate|geometry|vibrational|"
    r"submit|execute|start|launch)\s+){0,5}$"
)
_STAGE_DEFERRED = re.compile(
    r"[ \t]*(?P<stage>(?:这一步|阶段|计算)[ \t]*)?(?:先)?"
    r"(?:(?P<hold>暂缓|不跑|不算)|跳过|取消|省略|不做|别算)|"
    r"\s+(?:(?:step|stage|calculation)\s+)?(?:should|must|shall)\s+not\s+be\s+"
    r"(?:run|performed|started|submitted)\b"
)


def _phonon_scope(goal: str) -> tuple[str, bool]:
    """Classify each mention locally; a deferred method is not a new route."""
    review = False

    def method(match: re.Match[str]) -> str:
        nonlocal review
        before = goal[max(0, match.start() - 72):match.start()]
        after = goal[match.end():match.end() + 64]
        if (_STAGE_EXCLUSION.search(before) or _STAGE_DEFERRED.match(after)
                or re.search(r"(?:排除|暂不考虑|再(?:考虑|提出|讨论|建议)|以后再做|是否需要|除非[^,;\uff0c\uff1b。]{0,12}依赖)\s*$|"
                             r"\b(?:without|do not|don't|no)\s+(?:(?:run|computing|new|any)\s+){0,3}$", before)
                or re.match(r"(?:计算|色散)?(?:本轮|这次)?(?:暂缓|先不做|不要做|不做|暂不做)", after)):
            return " "
        if (re.search(r"(?:只查|仅查|查看|读取|分析|检查|核对|已有|旧的|上次|"
                      r"\b(?:read|inspect|review|existing|previous)\b)[^,;\uff0c\uff1b。]{0,24}$", before)
                and re.match(r"\s*(?:计算|色散|谱)?(?:的)?(?:已有|旧的?)?(?:输出|结果|日志)|"
                             r"\s+(?:calculation\s+)?(?:outputs?|results?|logs?)\b", after)):
            review = True
            return " "
        return match.group()

    positive = re.sub(r"声子|(?<![a-z0-9_])phonons?(?![a-z0-9_])", method, goal)
    return positive, review


def _vasp_stages(goal: str) -> tuple[list[str], bool]:
    """Read stage order and exclusions together before removing negated method names."""
    stages: list[str] = []
    excluded = False
    for match in re.finditer(
        r"(?P<relax>优化|弛豫|\b(?:relax(?:ed|ation)?|optimi[sz](?:ation|ed|e))\b)|"
        r"(?P<static>静态|单点|\b(?:static|single[- ]point)\b)|"
        r"(?P<frequency>频率|\bfrequenc(?:y|ies)\b)", goal,
    ):
        after = goal[match.end():match.end() + 64]
        deferred = _STAGE_DEFERRED.match(after)
        if (deferred and deferred["hold"] and not deferred["stage"]
                and match.lastgroup == "frequency" and stages == ["relax", "static"]):
            # A launch instruction appended to the last stage can lack a
            # sentence break. Keep that stage in the disabled preview.
            rest = after[deferred.end():].lstrip(" \t,.\uff0c\u3002")
            if _LAUNCH_HOLD.match(after, deferred.start("hold")) or _LAUNCH_HOLD.match(rest):
                deferred = None
        if deferred or _STAGE_EXCLUSION.search(goal[max(0, match.start() - 64):match.start()]):
            excluded = True
        if match.lastgroup and (not stages or stages[-1] != match.lastgroup):
            stages.append(match.lastgroup)
    return stages, excluded


def launch_restricted(question: str, steps: Sequence[AutonomousToolStep] | None) -> bool:
    """Distinguish a deferred launch from excluding NEB in a different calculation."""
    question = _intent_scope(question)
    excludes_neb = False
    for match in _EXCLUDED_RUN.finditer(question):
        if steps is None or not re.match(
            r"\s*(?:ci-?)?neb(?![a-z0-9_])", question[match.end():match.end() + 32], re.I,
        ):
            return True
        excludes_neb = True
    if excludes_neb and steps:
        # An automatic plan has no steps yet. Check again after generation.
        # Never treat an unbound submission as an unrelated calculation.
        prepared = {
            step.step_id: step.arguments.get("task_id")
            for step in steps if step.tool_name == "chem_compute_project_prepare"
        }
        for step in steps:
            args = step.arguments
            raw_family = args.get("task_family")
            family = raw_family.strip().casefold() if isinstance(raw_family, str) else ""
            if "neb" in family or family == "diffusion":
                return True
            if step.tool_name == "chem_compute_project_prepare" and not family:
                return True
            if step.tool_name == "chem_compute_project_submit":
                task = args.get("task_id")
                if not isinstance(task, str) or not task.strip() or not any(
                    prepared.get(parent) == task for parent in step.depends_on
                ):
                    return True
            if step.tool_name == "chem_compute_project_workflow":
                if args.get("action") == "status":
                    continue
                if args.get("action") != "create" or not args.get("branches"):
                    return True
    return bool(_LAUNCH_HOLD.search(question) or re.search(
        r"只(?:分析|检查|查看|读|看|提取|解析|生成输入|预览)|怎么计算|如何计算|"
        r"\bno\s+submit(?:ting)?\b|"
        r"\b(?:read[- ]only|dry[- ]run|how (?:do I|to) calculate)\b", question, re.I,
    ))


def submission_conflict(
    question: str, steps: Sequence[AutonomousToolStep] | None, *, workflow_preview: bool = False,
    planning_sweep: bool = False,
) -> bool:
    """Apply the same restriction to newly planned steps and persisted dispatches.

    A queued recipe has no inspectable project steps at this boundary. It can
    still be observed, but never dispatched on a no-submission instruction.
    """
    if not launch_restricted(question, steps):
        return False
    if steps is None:
        return True
    return any(
        step.tool_name not in {"chem_compute_project_analyze", "chem_compute_project_status",
                               "chem_compute_project_tasks", "chem_compute_project_free_energy"}
        and not (workflow_preview and step.tool_name == "chem_compute_project_workflow"
                 and step.arguments.get("execute") is False and step.arguments.get("start_on_create") is False)
        and not (planning_sweep and step.tool_name == "chem_compute_campaign_plan_followups")
        and not (step.tool_name in {"chem_compute_project_prepare", "chem_compute_project_recover"}
                 and step.arguments.get("execute") is False)
        for step in steps
    )


def research_execution_conflict(
    question: str, *, steps: Sequence[AutonomousToolStep] | None = None, planning_sweep: bool = False,
) -> str | None:
    """Recheck explicit restrictions on previously persisted plans before dispatch."""
    if preview_only(question) or submission_conflict(question, steps, planning_sweep=planning_sweep):
        return "read_only_request_excludes_execution"
    if "vasp" in question.casefold() and "requested_stages" in _classify_goal(question).target_system:
        return "vasp_workflow_stage_conflict"
    return None


def _operation_kind(goal: str) -> str | None:
    """Recognize project operations before matching method words like 'single point'."""
    if re.search(r"(?:只看|查看|检查|查询|列出|show|inspect|check).{0,16}(?:队列|queue|squeue)", goal):
        return "scheduler_status"
    if re.search(r"续算|接着跑|继续计算|重启计算|\b(?:resume|restart)\b", goal):
        return "project_recovery"
    if re.search(r"卡住|作业状态|任务进度|\b(?:stalled|job status)\b", goal):
        return "project_status"
    if re.search(r"检查|核对|验证|预检|\b(?:check|validate|preflight)\b", goal) and re.search(
        r"输入|incar|kpoints|potcar|\binputs?\b", goal
    ):
        return "input_check"
    return None


def _gas_conformer_stability(goal: str) -> bool:
    return bool(
        re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"气相|\bgas[- ]phase\b", goal)
        and re.search(r"相对稳定性|\brelative stability\b", goal)
    )


def _conformer_thermal_excluded(goal: str) -> bool:
    return _gas_conformer_stability(goal) and bool(re.search(
        r"只(?:比较|看|算|计算|考虑)?(?:电子能|单点能)|"
        r"(?:不|无需|不要|不用|禁止)\s*(?:重新|再)?(?:进行|运行|计算|算|比较|做|跑|考虑)?\s*"
        r"(?:吉布斯|振动)?(?:自由能|热化学|频率)|"
        r"\bonly (?:the )?(?:electronic|single[- ]point) energ(?:y|ies)\b|"
        r"\b(?:electronic|single[- ]point) energ(?:y|ies) only\b|"
        r"\b(?:without|no|not|do not|don't|skip) (?:re)?(?:calculat(?:e|ing) |run(?:ning)? |doing )?"
        r"(?:(?:a|the|new|vibrational|gibbs) ){0,3}(?:free energ(?:y|ies)|thermochemistry|frequenc(?:y|ies))\b",
        goal,
    ))


def _che_uphill_goal(goal: str) -> bool:
    """Recognize uphill/downhill steps within one pathway or across competing branches."""
    return bool(re.search(r"步骤|哪一?步|(?:反应|竞争)(?:路径|分支)|分叉|基元反应|\b(?:steps?|competing pathways?)\b", goal)
                and re.search(r"上坡|下坡|吸能|放能|\b(?:uphill|downhill)\b", goal))


def _barrier_gap_goal(goal: str) -> bool:
    """Request for missing evidence, not an instruction to calculate a rate or start NEB."""
    return bool(re.search(r"路径|分支|分叉", goal)
                and re.search(r"哪.{0,5}快|快慢|速率|势垒|过渡态", goal)
                and re.search(r"还缺|缺哪|还需|补算|补哪些|还要补", goal)
                and not re.search(r"(?:不用|不采用|不使用|without)\s*che|恒电位|非电化学|"
                                  r"气相(?:异构化|反应|分解|构象)|gas[- ]phase reaction", goal, re.I))


def _che_step_goal(goal: str) -> bool:
    """A potential-dependent reaction step, not just a plot of state levels."""
    goal = re.sub(r"(?:不算|不查|无需|不计算)\s*(?:反应|这一步|这步)自由能", "", goal.casefold())
    return _barrier_gap_goal(goal) or _che_uphill_goal(goal) or bool(re.search(
        r"(?:反应|(?:这|该|一|每|各)一?步|基元步骤)(?:的)?(?:反应)?\s*(?:自由能|δg)"
        r"|(?:reaction|step) free energy|[a-z0-9]\*\s*(?:到|变成|→|->)\s*[a-z0-9]+\*"
        r".{0,36}(?:自由能(?!图)|δg)", goal,
    ))


def _gaussian_opt_to_orca_sp(goal: str) -> bool:
    """Only an ordered output → new input request resolves the two engine names."""
    if re.findall(r"(?<![a-z0-9_])(?:gaussian|orca|vasp)(?![a-z0-9_])", goal) != ["gaussian", "orca"]:
        return False
    source = re.search(r"gaussian\s*(?:的)?(?:几何|结构)?优化(?:的)?(?:结果|输出|日志|构型|结构)", goal)
    if not source:
        return False
    target = re.sub(r"(?:不|不要|别|勿|无需|禁止)(?:再|重新|重做|做)?优化", "", goal[source.end():])
    return bool(
        "优化" not in target
        and re.search(r"(?:换(?:成|用)?|改用|转到|用|在)\s*orca\s*(?:里|中)?\s*(?:做|算|准备|生成|计算)?\s*单点", target)
        and not re.search(r"(?:不|不要|别|禁止|无需|勿)(?:再)?(?:换(?:成|用)?|改用|转到|用|在)\s*orca", target)
    )


def _classify_goal(user_goal_text: str) -> _GoalClassification:
    """Recognize planning topics, without inferring final models or parameters.

    Specific topics precede their generic parents. Latin terms are matched at word
    boundaries so e.g. "dosage" and "circuit" cannot select DOS and IRC routes.
    Multiple independent topics remain visible to the planning entry point.
    """
    goal, phonon_review = _phonon_scope(_positive_goal(user_goal_text))
    operation = _operation_kind(_EXCLUDED_RUN.sub(" ", goal))
    if operation:
        return _GoalClassification(operation, operation, {"system_class": "project"}, [operation])
    # Spectroscopic IR may be separated from its observable by a clause.
    # Do not route an elemental Ir or a bare acronym to spectrum analysis.
    if (re.search(r"(?<![a-zA-Z0-9_])IR(?![a-zA-Z0-9_])", user_goal_text)
            and re.search(r"峰位|峰强|光谱|谱图|\b(?:peaks?|spectra)\b", goal)):
        goal += " infrared"
    trajectory_diffusion = bool(
        re.search(r"轨迹|trajectory|trajectories|\.xtc|\.trr", goal)
        and re.search(r"扩散系数|diffusion coefficient|diffusivity", goal)
    )
    if trajectory_diffusion:
        goal = re.sub(r"扩散系数|diffusion coefficients?|diffusivity", " msd ", goal)
    if re.search(r"gaussian|orca", goal) and re.search(
        r"优化.{0,12}频率|optimi[sz].{0,24}frequenc", goal
    ):
        goal += " thermochemistry"
    conformer_stability = _gas_conformer_stability(goal)
    # Method exclusions such as "不做频率" are absent from the positive goal.
    if _conformer_thermal_excluded(user_goal_text.casefold()):
        goal = re.sub(r"自由能|热化学|free energ(?:y|ies)|thermochemistry", " ", goal)
        if re.search(r"电子能|\belectronic energ(?:y|ies)\b", goal):
            goal += " single point energy"
    elif conformer_stability:
        goal += " thermochemistry"
    if _goal_has_term(goal, "vasp"):
        stages, excluded = _vasp_stages(user_goal_text.casefold())
        if not excluded and stages == ["relax", "static", "frequency"]:
            return _GoalClassification("vasp_relax_static_frequency", "relax → static → frequency",
                                       {"system_class": "periodic_solid"}, ["structure", "energy", "frequencies"])
        if len(set(stages)) == 3:
            return _GoalClassification("ambiguous", "confirm VASP stage order",
                                       {"system_class": "periodic_solid", "requested_stages": stages}, [])
    supported_metal = (
        re.search(r"载体|基底|\b(?:support|substrate)\b", goal)
        and re.search(r"锚定|分散|单原子|\b(?:anchoring|dispersion|isolated atoms?)\b", goal)
        and re.search(r"聚集|团聚|团簇|\b(?:aggregation|clustering|clusters?)\b", goal)
    )
    if supported_metal or ("团簇" in goal and "形成能" in goal and "稳定性" in goal):
        return _GoalClassification("site_stability", "site and cluster stability",
                                   {"system_class": "surface"}, ["formation_energy", "site_stability"])
    if "vasp" in goal and re.search(r"mace|sevennet|mlip|机器学习势", goal) and re.search(
        r"预优化|筛选|筛查|screen|pre.?relax", goal
    ):
        return _GoalClassification("ml_dft_screening", "ML screening and DFT refinement",
                                   {"system_class": "candidate_set"}, ["ranking", "dft_energy"])
    if not re.search(r"(?:不用|不采用|不使用|without)\s*che|非电化学", goal) and (
        (_goal_has_term(goal, "che") and (re.search(r"自由能|free energy|δg", goal) or _che_uphill_goal(goal))) or (
            _che_step_goal(goal) and "恒电位" not in goal
            and re.search(r"(?<!静)电位(?!能)|(?<![a-z])(?:rhe|she)(?![a-z])|\d\s*v(?![a-z])", goal)
        )
    ):
        return _GoalClassification("che_free_energy", "computational hydrogen electrode",
                                   {"system_class": "electrochemistry"}, ["free_energy_diagram"])
    rules = (
        (
            "md_trajectory_analysis",
            "molecular_dynamics_trajectory",
            (
                "trajectory analysis",
                "rdf",
                "msd",
                "radial distribution",
                "mean square displacement",
                "mean squared displacement",
                "轨迹分析",
                "径向分布",
                "均方位移",
            ),
            ("trajectory_statistics", "radial_distribution", "coordination_number"),
        ),
        (
            "charged_defect",
            "charged_defect",
            (
                "charged defect",
                "charged defects",
                "charged vacancy",
                "带电缺陷",
                "带电空位",
                "缺陷电荷态",
            ),
            ("charged_defect_formation_energy", "charge_state_stability"),
        ),
        (
            "transition_state_irc",
            "molecular_or_reaction",
            ("transition state", "transition-state", "irc", "过渡态", "内禀反应坐标"),
            ("transition_state", "reaction_path", "imaginary_frequency"),
        ),
        (
            "electronic_structure",
            "periodic_solid",
            (
                "dos",
                "pdos",
                "density of states",
                "band structure",
                "electronic structure",
                "能带",
                "态密度",
                "电子结构",
            ),
            ("density_of_states", "projected_density_of_states", "band_structure"),
        ),
        (
            "phonon",
            "periodic_solid",
            ("phonon", "phonons", "声子"),
            ("phonon_frequencies", "phonon_dispersion", "imaginary_modes"),
        ),
        (
            "elastic",
            "periodic_solid",
            (
                "elastic",
                "elasticity",
                "bulk modulus",
                "shear modulus",
                "弹性",
                "杨氏模量",
                "体积模量",
                "剪切模量",
            ),
            ("elastic_tensor", "bulk_modulus", "shear_modulus"),
        ),
        (
            "aimd",
            "finite_temperature_system",
            (
                "aimd",
                "ab initio molecular dynamics",
                "first-principles molecular dynamics",
                "从头算分子动力学",
                "第一性原理分子动力学",
            ),
            ("finite_temperature_stability", "trajectory_observables"),
        ),
        (
            "spectroscopy",
            "molecular_or_periodic_system",
            ("raman", "infrared", "ir spectrum", "ir peak", "ir peaks", "红外", "拉曼"),
            ("infrared_spectrum", "raman_activity", "mode_assignment"),
        ),
        (
            "surface_coverage",
            "surface",
            ("surface coverage", "adsorbate coverage", "coverage-dependent", "coverage and selectivity",
             "覆盖度", "表面覆盖"),
            ("coverage_dependent_energy", "site_occupancy"),
        ),
        (
            "solvent_interface",
            "solvated_or_interface",
            (
                "solvent",
                "solvation",
                "electrolyte interface",
                "solid-liquid interface",
                "溶剂",
                "固液界面",
                "电解液界面",
            ),
            ("solvation_effect", "interface_structure", "environment_dependent_energy"),
        ),
        (
            "surface_adsorption",
            "surface",
            ("adsorption", "adsorb", "adsorbate", "吸附"),
            ("adsorption_energy", "adsorption_sites"),
        ),
        (
            "reaction_mechanism",
            "molecular_or_reaction",
            (
                "reaction mechanism", "reaction pathway", "reaction pathways",
                "radical coupling", "cross-coupling mechanism", "反应机理", "反应机制",
                "反应路径", "反应历程", "自由基偶联", "脱卤到偶联", "偶联路径",
            ),
            ("reaction_path", "competing_pathways", "activation_barriers"),
        ),
        (
            "diffusion",
            "solid_state",
            ("diffusion", "migration barrier", "neb", "扩散", "迁移势垒"),
            ("diffusion_barrier",),
        ),
        (
            "defect_stability",
            "defect",
            ("defect", "defects", "vacancy", "vacancies", "缺陷", "空位"),
            ("defect_formation_energy",),
        ),
        (
            "single_point_energy",
            "molecular_system",
            (
                "single-point energy",
                "single point energy",
                "single-point",
                "single point",
                "sp energy",
                "单点能",
                "静态单点",
                "orca 单点",
                "orca单点",
                "单点计算",
                "单点能量",
            ),
            ("electronic_energy",),
        ),
        (
            "thermochemistry",
            "molecular_or_reaction",
            (
                "thermochemistry",
                "reaction energy",
                "formation energy",
                "free energy",
                "热化学",
                "反应能",
                "自由能",
            ),
            ("relative_conformer_stability",) if conformer_stability else ("reaction_energy",),
        ),
        (
            "ml_screening",
            "dataset_or_candidate_set",
            (
                "ml",
                "machine learning",
                "screen",
                "screening",
                "surrogate",
                "机器学习",
                "筛选",
                "代理模型",
            ),
            ("candidate_ranking",),
        ),
        (
            "molecular_dynamics",
            "finite_temperature_system",
            ("molecular dynamics", "gromacs", "openmm", "lammps", "分子动力学"),
            ("finite_temperature_stability", "trajectory_observables"),
        ),
    )
    matches: list[tuple[str, str, tuple[str, ...]]] = [
        (kind, system_class, properties)
        for kind, system_class, terms, properties in rules
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    if (re.search(r"构象|\bconformers?\b", goal)
            and re.search(r"初筛|力场|\b(?:mmff94|uff|force field)\b", goal)
            and re.search(r"量化|单点|\b(?:quantum|pyscf|dft|single[- ]point)\b", goal)
            and re.search(r"排序|顺序|相反|不一致|\b(?:ranking|order|disagree)\b", goal)
            and not _new_quantum_run_requested(goal)
            and all(item[0] == "single_point_energy" for item in matches)):
        matches = [("conformer_order_review", "molecular_system", ("screening_order",))]
    if (not matches and "smiles" in goal
            and re.search(r"优化|\boptimi[sz]\w*", goal)
            and re.search(r"极小值|局部最低|振动峰|振动频率|\b(?:minimum|minima|vibrational frequencies)\b", goal)):
        matches = [("molecular_minimum_review", "molecular_system", ("optimized_geometry", "harmonic_frequencies"))]
    infrared = re.search(r"红外|(?<![a-z0-9_])(?:infrared|ir)(?![a-z0-9_])", goal)
    screen_ir = _smiles_conformer_ir(goal) and all(item[0] == "spectroscopy" for item in matches)
    if screen_ir:
        matches = [("conformer_screening", "molecular_system",
                    ("candidate_geometries", "conformer_population", "infrared_spectrum"))]
    # A formula and a named vibration identify a property, not an isomer.
    # A separately verified graph can be supplied as available_resources.smiles.
    elif (("smiles" in goal or ("分子式" in goal and _explicit_bond_stretch(goal)))
          and all(item[0] == "spectroscopy" for item in matches)
          and (infrared or _explicit_bond_stretch(goal))
          and re.search(r"峰|伸缩|\b(?:peaks?|bands?|stretch(?:ing)?)\b", goal)
          and not re.search(r"构象|实验|实测|日志|已有|同位素|氘|拉曼|\b(?:conformers?|measured|experimental|logs?|outputs?|isotope|raman)\b", goal)
          and not _new_quantum_run_requested(goal)):
        minimum_properties = ("optimized_geometry", "harmonic_frequencies")
        matches = [("molecular_minimum_review", "molecular_system",
                    minimum_properties + (("infrared_spectrum",) if infrared else ()))]
    # "Screen conformers" by itself does not request machine learning.
    if (re.search(r"构象|\bconformers?\b", goal)
            and (not matches or ("smiles" in goal and {item[0] for item in matches} == {"ml_screening"}
                 and not re.search(r"机器学习|代理模型|machine learning|surrogate|(?<![a-z])ml(?![a-z])", goal)))
            and re.search(r"低能|构象搜索|筛选|\blow[- ]energy\b|\bconformer (?:search|screening)\b", goal)
            and not _new_quantum_run_requested(goal)):
        matches = [("conformer_screening", "molecular_system", ("candidate_geometries",))]
    if not matches and _imaginary_mode_review(goal):
        matches.append(("spectroscopy", "molecular_system", ("imaginary_mode_review",)))
    if not matches and _bond_mode_inventory(goal):
        matches.append(("spectroscopy", "molecular_system", ("stretch_identity",)))
    if not matches and (_peak_evidence_review(goal) or _peak_redraw(goal) or _peak_identity_review(goal)
                        or _conformer_fingerprint_review(goal)):
        matches.append(("spectroscopy", "molecular_system", ("peak_evidence_inventory",)))
    if not matches and _peak_shift_inventory(goal):
        matches.append(("spectroscopy", "molecular_system", ("spectral_peak_shift",)))
    water_sp_reuse = (
        (re.search(r"构象|\bconformers?\b", goal)
         or (re.search(r"气相|\bgas[- ]phase\b", goal)
             and re.search(r"分子结构|振动|频率|\b(?:geometry|vibrations?|frequencies)\b", goal)))
        and re.search(r"水溶液|水相|水中|水里|\b(?:water|aqueous)\b", goal)
        and re.search(r"单点|\bsingle[- ]point\b", goal)
        and re.search(r"复用|沿用|缺少?|还差|只差|\b(?:reuse|missing|remaining)\b", goal)
        and not _new_quantum_run_requested(goal)
    )
    water_order = _water_order_review(goal)
    if water_sp_reuse or water_order:
        matches = [item for item in matches if item[0] != "single_point_energy"]
    population = not screen_ir and _conformer_population_review(goal)
    # A TS included in an archive is not a request to trace its reaction path.
    if (population and re.search(r"(?:其中|另有|包含|一份|混有).{0,12}过渡态|\bincluding (?:a )?transition[- ]state\b", goal)
            and not re.search(r"内禀反应坐标|路径|连接|验证过渡态|\b(?:irc|pathway|verify)\b", goal)):
        matches = [item for item in matches if item[0] != "transition_state_irc"]
    if water_sp_reuse or water_order or population or (
        re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"气相|\bgas[- ]phase\b", goal)
        and re.search(r"水溶液|水相|水中|\b(?:water|aqueous)\b", goal)
        and re.search(r"重算|复用|沿用|重新计算|\b(?:reuse|recalculate|rerun|redo)\b", goal)
    ):
        reuse_properties = ("existing_calculation_inventory",)
        if population and _population_ir_review(goal) and all(item[0] == "spectroscopy" for item in matches):
            # Visibility depends on the population review, not a separate new IR calculation.
            matches = []
            reuse_properties += ("conformer_population", "infrared_spectrum")
        matches.append(("conformer_reuse", "molecular_system", reuse_properties))
    torsion_review = (re.search(r"扫描|\bscans?\b", goal)
                      and re.search(r"旋转|二面角|扭转|\b(?:rotational?|dihedral|torsion(?:al)?)\b", goal)
                      and not _new_quantum_run_requested(goal))
    if (torsion_review and re.search(r"最高|峰顶|峰值|极大值|\b(?:highest|peak|maximum|maxima)\b", goal)
            and re.search(r"过渡态|鞍点|\b(?:transition[- ]state|saddle|ts)\b", goal)
            and not re.search(r"内禀反应坐标|\birc\b", goal)
            and all(item[0] == "transition_state_irc" for item in matches)):
        matches = [("scan_ts_candidate", "molecular_system", ("sampled_peak_geometry", "saddle_verification"))]
    elif torsion_review and re.search(r"势垒|能垒|\bbarriers?\b", goal):
        matches.append(("scan_barrier", "molecular_system", ("sampled_rotation_energy_differences",)))
    elif (
        re.search(r"二面角|扭转角?|\b(?:dihedral|torsion(?:al)?)\b", goal)
        and re.search(r"扫描|\bscans?\b", goal)
        and re.search(r"最低|最小能|极小值|\b(?:lowest|minimum|minima)\b", goal)
    ):
        matches.append(("scan_minimum", "molecular_system", ("lowest_sampled_geometry",)))
    if (
        _md_energy_analysis_requested(goal)
        and not _new_md_run_requested(goal)
        and not any(kind == "md_trajectory_analysis" for kind, _, _ in matches)
    ):
        matches.insert(
            0,
            (
                "md_trajectory_analysis",
                "molecular_dynamics_output",
                ("energy_time_series", "sampling_diagnostics"),
            ),
        )
    requested_md_analyses = [
        name
        for name, terms in (
            ("rdf", ("rdf", "radial distribution", "径向分布")),
            ("msd", ("msd", "mean square displacement", "mean squared displacement", "均方位移")),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ] + (["energy"] if _md_energy_analysis_requested(goal) else [])
    md_properties = {
        "rdf": ("radial_distribution",),
        "msd": ("mean_squared_displacement",),
        "energy": ("energy_time_series", "sampling_diagnostics"),
    }
    if requested_md_analyses:
        matches = [
            (
                kind,
                system_class,
                tuple(
                    prop
                    for observable in requested_md_analyses
                    for prop in md_properties[observable]
                ),
            )
            if kind == "md_trajectory_analysis"
            else (kind, system_class, properties)
            for kind, system_class, properties in matches
        ]
    transferred = _gaussian_opt_to_orca_sp(goal)
    if (all(item[0] == "single_point_energy" for item in matches)
            and re.search(r"(?<![a-z0-9_])orca(?![a-z0-9_])", goal)
            and (transferred or (
                re.search(r"(?:同一|相同|固定|原)(?:个|的)?(?:构型|几何|结构|构象)", goal)
                and re.search(r"(?:算|做|准备|生成|预览|跑).{0,18}单点|单点计算", goal)))
            and (transferred or not matches or re.search(r"(?:不|不要|别|勿|无需|禁止)(?:再|重新|重做|做)?优化", goal))
            and not re.search(r"先优化|优化后再|优化再|拉曼|频率|vasp|pyscf|"
                              r"(?:别|不要|禁止|无需|不必|不用|不)\s*(?:在|用)?\s*orca|"
                              r"(?:别|不要|禁止|无需|不必|不用|不)(?:再|重新)?(?:做|算|计算).{0,10}单点", goal)):
        matches = [("fixed_geometry_review", "molecular_system", ("fixed_geometry_single_point",))]
    output_engines, output_analyses = _quantum_output_request(goal, phonon_review=phonon_review)
    existing_quantum_output = bool(
        output_engines is not None and not _new_quantum_run_requested(goal)
    )
    if existing_quantum_output:
        matches.insert(
            0,
            ("quantum_output_analysis", "existing_quantum_output", ("calculation_output",)),
        )
    kinds = {item[0] for item in matches}
    # Keep the more specific route; do not infer an unrelated extra calculation.
    suppressed: set[str] = set()
    if existing_quantum_output and (conformer_stability or _vibration_stability_review(goal)):
        suppressed.add("thermochemistry")
    if (existing_quantum_output and {"gaussian", "orca"}.intersection(output_engines or [])
            and re.search(r"自由能|free energy|gibbs|热化学|thermochemistry", goal)):
        suppressed.add("thermochemistry")
    if (
        existing_quantum_output
        and "dos" in output_analyses
        and not any(
            _goal_has_term(goal, term)
            for term in ("band", "bands", "electronic structure", "能带", "电子结构")
        )
    ):
        suppressed.add("electronic_structure")
    if "charged_defect" in kinds:
        suppressed.update({"defect_stability", "thermochemistry"})
    if "defect_stability" in kinds:
        suppressed.add("thermochemistry")
    if "thermochemistry" in kinds or "quantum_output_analysis" in kinds:
        suppressed.add("single_point_energy")
    if "surface_coverage" in kinds:
        suppressed.add("surface_adsorption")
    if "aimd" in kinds:
        suppressed.add("molecular_dynamics")
    elif "md_trajectory_analysis" in kinds:
        if "molecular_dynamics" in kinds and _new_md_run_requested(goal):
            suppressed.add("md_trajectory_analysis")
        else:
            suppressed.add("molecular_dynamics")
    matches = [item for item in matches if item[0] not in suppressed]
    if not matches:
        return _GoalClassification(
            research_task_kind="ambiguous",
            normalized_question="ambiguous question: clarification required before route planning",
            target_system={"system_class": "unknown"},
            target_properties=[],
        )
    primary_kind, system_class, _ = matches[0]
    properties = list(dict.fromkeys(prop for _, _, props in matches for prop in props))
    return _GoalClassification(
        research_task_kind=primary_kind,
        normalized_question=f"{primary_kind} question: " + ", ".join(properties),
        target_system={
            "system_class": system_class,
            "requested_task_kinds": [kind for kind, _, _ in matches],
            "requested_md_analysis_kinds": requested_md_analyses,
            **(
                {
                    "requested_quantum_output_engines": output_engines,
                    "requested_quantum_output_analyses": output_analyses,
                }
                if existing_quantum_output
                else {}
            ),
        },
        target_properties=properties,
    )


def _stretch_targets(goal: str) -> list[tuple[str, str]]:
    """Explicit element pairs, independent of bond order or mode assignment."""
    return [(a.capitalize(), b.capitalize()) for a, b in re.findall(
        r"(?<![a-z])([chonspf]|cl|br)\s*[-\u2010-\u2014\u2212]\s*([chonspf]|cl|br)(?![a-z])"
        r"\s*(?:键的?|的)?\s*(?:伸缩|stretch(?:ing)?\b)", goal, re.I,
    )]


def _explicit_bond_stretch(goal: str) -> bool:
    """A named bond stretch can ask for a harmonic position without asking for IR intensity."""
    return bool(_stretch_targets(goal))


def _bond_mode_inventory(goal: str) -> bool:
    """An explicit bond and a peak correspondence question, not a request to compute."""
    return bool(
        re.search(r"伸缩|同类键|(?<![a-z])(?:[chonspf]|cl|br)\s*[-\u2010-\u2014\u2212]\s*(?:[chonspf]|cl|br)(?![a-z])|\bstretch(?:ing)?\b", goal)
        and re.search(r"峰|振动|模式|\b(?:peaks?|modes?|bands?)\b", goal)
        and re.search(r"同一|相同|对应|对上|配对|匹配|\b(?:same|match(?:ing)?|correspond\w*)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _conformer_fingerprint_review(goal: str) -> bool:
    """Require vibrational context; a molecular fingerprint is not necessarily a spectrum."""
    return bool(
        re.search(r"指纹(?:区|带|峰)|\bfingerprint (?:region|bands?|peaks?)\b", goal)
        and re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"分辨|区分|辨别|识别|\b(?:distinguish|discriminate|differentiate)\w*\b", goal)
        and not re.search(r"拉曼|核磁|质谱|同位素|布居|比例|分子指纹|\b(?:raman|nmr|morgan|isotope|population)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _peak_identity_review(goal: str) -> bool:
    """A peak identification question alone does not specify the spectral channel."""
    numbered = (re.search(r"\d\s*(?:cm\s*(?:⁻¹|\^?[-\u2212]1))?\s*附近", goal)
                and "峰" in goal and re.search(r"说明|证明|确认|鉴定|判定|确定|归属", goal))
    shared_mode = (re.search(r"相邻峰|邻近峰|[两2]个?峰", goal)
                   and re.search(r"同一(?:个|种)?(?:振动|模式)|相同的?振动", goal))
    return bool(
        (numbered or shared_mode)
        and not re.search(r"拉曼|衍射|核磁|色谱|质谱|\b(?:raman|xrd|nmr)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _peak_redraw(goal: str) -> bool:
    return bool(re.search(r"\d\s*(?:cm\s*(?:⁻¹|\^?[-\u2212]1))?\s*附近", goal)
                and "峰" in goal and re.search(r"重画|重绘", goal)
                and not _new_quantum_run_requested(goal))


def _peak_evidence_review(goal: str) -> bool:
    return bool(
        re.search(r"红外峰|(?:某|一)[支个]峰|\b(?:one|single|ir) (?:peak|band)\b", goal)
        and re.search(r"已有|旧结果|已算|回执|\b(?:existing|archived|previous)\b", goal)
        and re.search(r"够|还差|还缺|补算|\b(?:enough|missing|sufficient)\b", goal)
        and not re.search(r"拉曼|衍射|核磁|\b(?:raman|xrd|nmr)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _peak_shift_inventory(goal: str) -> bool:
    """A peak shift alone identifies neither the spectral channel nor a mode."""
    return bool(
        re.search(r"谱图|光谱|\bspectra\b", goal)
        and re.search(r"峰|\bpeaks?\b", goal)
        and re.search(r"位移|偏移|红移|蓝移|\bshift\w*\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _smiles_conformer_ir(goal: str) -> bool:
    """An ensemble spectrum needs multiple starting geometries, not just an IR plot."""
    return bool(
        "smiles" in goal and re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"常见|占比|比例|丰度|布居|主要|\b(?:populations?|abundance|prevalent|dominant|common)\b", goal)
        and re.search(r"红外|(?<![a-z0-9_])(?:infrared|ir)(?![a-z0-9_])", goal)
        and not re.search(r"拉曼|日志|已有输出|轨迹|动力学|\b(?:raman|logs?|outputs?|trajectory|md)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _population_ir_review(goal: str) -> bool:
    """A peak distribution alone is not an ensemble population question."""
    return bool(
        re.search(r"指纹区|红外|\b(?:fingerprint region|infrared|ir)\b", goal)
        and re.search(r"构象的?(?:平衡)?(?:占比|比例|丰度|布居|分布)|\bconformer populations?\b", goal)
        and not re.search(r"拉曼|\braman\b", goal)
    )


def _gas_population_water_gaps(goal: str) -> bool:
    """Gas-phase abundance first, then evidence still missing in solution."""
    return bool(
        re.search(r"频率|热化学|\b(?:frequenc(?:y|ies)|thermochemistry)\b", goal)
        and re.search(r"气相(?:的)?(?:构象)?(?:平衡)?(?:含量|占比|比例|丰度|布居)|"
                      r"\bgas[- ]phase (?:conformer )?(?:populations?|abundance)\b", goal)
        and re.search(r"(?:水中|水里|水相|水溶液).{0,10}(?:还差|缺|还需|补)|"
                      r"\b(?:missing|need(?:ed)?) .{0,20}\b(?:water|aqueous)\b", goal)
        and not re.search(r"动力学|轨迹|\b(?:trajectory|md)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _conformer_population_review(goal: str) -> bool:
    """Review existing conformers; room temperature is not a numeric condition."""
    if _gas_population_water_gaps(goal):
        return True
    return bool(
        (re.search(r"构象|\bconformers?\b", goal)
         or (re.search(r"极小值|\bminima\b", goal) and re.search(r"重复|去重|\bduplicates?\b", goal)))
        and (re.search(r"室温|常温|\b(?:room|ambient) temperature\b", goal)
             or (re.search(r"气相|\bgas[- ]phase\b", goal)
                 and (_population_ir_review(goal)
                      or re.search(r"频率|热化学|\b(?:frequenc(?:y|ies)|thermochemistry)\b", goal))))
        and re.search(r"常见|占比|比例|丰度|布居|分布|\b(?:populations?|abundance|prevalent)\b", goal)
        and not re.search(r"溶剂|水相|水里|水中|溶液|动力学|轨迹|\b(?:water|aqueous|solvent|solution|trajectory|md)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _water_order_review(goal: str) -> bool:
    # Gas thermal data plus aqueous single points warrant an inventory, not populations.
    population_check = (
        re.search(r"单点|\bsingle[- ]points?\b", goal)
        and re.search(r"构象(?:在(?:水|溶液|水溶液)中)?(?:的)?(?:比例|占比|丰度|布居)|\bconformer populations?\b", goal)
    )
    return bool(
        re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"水溶液|水相|水中|水里|\b(?:water|aqueous)\b", goal)
        and (re.search(r"稳定(?:性)?(?:顺序|次序|排序)|\bstability (?:order|ranking)\b", goal)
             or (re.search(r"气相|\bgas[- ]phase\b", goal)
                 and (population_check or re.search(r"更稳定|最稳定|稳定性|(?:一样|同样)稳定|\b(?:more stable|as stable|stability)\b", goal))))
        and not _new_quantum_run_requested(goal)
    )


def _imaginary_mode_review(goal: str) -> bool:
    """An existing negative molecular mode to inspect, not a request to launch an optimization."""
    return bool(
        re.search(r"虚频|\bimaginary (?:frequenc(?:y|ies)|modes?)\b", goal)
        and re.search(r"是否|需不需要|要不要|吗|噪声|诊断|哪些原子|\b(?:should|need|reason|noise|diagnose|which atoms)\b", goal)
        and not re.search(r"声子|晶体|周期|晶格|过渡态|红外|拉曼|\b(?:phonons?|vasp|outcar|crystal|periodic|irc|ts|raman|infrared)\b", goal)
    )


def _optimized_conformer_review(goal: str) -> bool:
    if (re.search(r"末态|终态|优化后(?:的)?结构", goal)
            and re.search(r"重合|重叠|重复|一样|相同", goal)
            and re.search(r"重算|补算|复用|去重|合并", goal)
            and not re.search(r"晶胞|周期|分子动力学|过渡态|轨道|电子态|自旋态|vasp|irc|gromacs|lammps", goal)
            and not _new_quantum_run_requested(goal)):
        return True
    return bool(
        re.search(r"构象|\bconformers?\b", goal)
        and re.search(r"优化(?:后的?)?(?:结果|结构|日志|输出)|\boptimi[sz](?:ed|ation) (?:structures|outputs|results|logs)\b", goal)
        and re.search(r"比较|对比|是否|能否|\b(?:compare|comparable|same)\b", goal)
        and not re.search(r"异构体|互变体|\b(?:isomers?|tautomers?|vasp|outcar|gromacs|lammps)\b", goal)
    )


def _vibration_stability_review(goal: str) -> bool:
    """Existing vibration reports, without assuming species, phase or energy basis."""
    return bool(
        not re.search(r"\b(?:vasp|outcar|gromacs|lammps|openmm)\b|分子动力学", goal)
        and re.search(r"振动|频率|\b(?:vibrational|frequenc(?:y|ies))\b", goal)
        and re.search(r"更稳定|稳定性|\b(?:more stable|stability)\b", goal)
        and re.search(r"输出|日志|旧结果|已有.{0,10}结果|\b(?:outputs?|logs?|existing results?)\b", goal)
    )


def _minimum_population_inventory(goal: str) -> bool:
    """Separate duplicate-minimum screening from new optimizations and statistical weights."""
    return bool(
        re.search(r"优化|极小值|\b(?:optimi[sz]\w*|minima|minimum)\b", goal)
        and re.search(r"频率|振动|\bfrequenc(?:y|ies)\b", goal)
        and re.search(r"结果|输出|日志|\b(?:outputs?|results?|logs?)\b", goal)
        and re.search(r"重复|去重|朝向|旋转|同一个?|\b(?:duplicates?|deduplicat\w*|rotat\w*|same)\b", goal)
        and re.search(r"布居|丰度|占比|简并度|\b(?:populations?|degenerac\w*)\b", goal)
        and not re.search(r"分子动力学|晶胞|周期|\b(?:vasp|md|gromacs|phonons?)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _mixed_population_inventory(goal: str) -> bool:
    """Two native log formats to audit, not an atomic population analysis."""
    return bool(
        all(_goal_has_term(goal, name) for name in ("orca", "gaussian"))
        and re.search(r"日志|输出|已有结果|\b(?:outputs?|logs?|results?)\b", goal)
        and re.search(r"构象|同(?:一|一个)?分子|\b(?:conformers?|same molecule)\b", goal)
        and re.search(r"布居|构象的?(?:占比|丰度|比例)|\bpopulations?\b", goal)
        and not re.search(r"原子|轨道|电子布居|自旋布居|布居分析|分子动力学|"
                          r"\b(?:mulliken|lowdin|löwdin|nbo|npa|atomic|orbital|electronic|vasp|md)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _single_point_geometry_audit(goal: str) -> bool:
    """Existing SP provenance, not a request to generate the next calculation."""
    return bool(
        re.search(r"单点|\bsingle[- ]point\b", goal)
        and re.search(r"优化|\boptimi[sz]ed\b|[两二2]份(?:计算)?(?:日志|输出)", goal)
        and re.search(r"结构|几何|构型|构象|\b(?:geometry|structure)\b", goal)
        and re.search(r"(?:核对|核实|检查|对照).{0,12}(?:几何|结构|构型)|用的是|是否(?:沿用|使用|相同|一致)|是不是同一|一致吗|相同吗|"
                      r"\b(?:did .{0,50}use|used|match(?:es)?)\b", goal)
        and not re.search(r"(?:换|改用|准备|生成|再做|重算|提交).{0,24}单点|vasp|分子动力学", goal)
        and not _new_quantum_run_requested(goal)
    )


def _molecular_output_inventory(goal: str) -> bool:
    """Inspect old molecular outputs before deciding on a calculation or comparison."""
    if _single_point_geometry_audit(goal):
        return True
    return _minimum_population_inventory(goal) or _mixed_population_inventory(goal) or bool(
        re.search(r"分子计算|量化计算|量子化学|分子量化|\b(?:gaussian|orca|molecular calculations?)\b", goal)
        and re.search(r"以前|已有|原来|之前|旧|文件|日志|输出|\b(?:existing|previous|files?|logs?|outputs?)\b", goal)
        and re.search(r"复用|沿用|重用|还能用|\breus(?:e|able)\b", goal)
        and not re.search(r"分子动力学|高分子|构象|水相|溶剂|\b(?:vasp|md|conformers?|solvent)\b", goal)
        and not _new_quantum_run_requested(goal)
    )


def _quantum_output_request(goal: str, *, phonon_review: bool = False) -> tuple[list[str] | None, list[str]]:
    """Recognize output inspection, without interpreting a path or choosing physics."""
    engines = [
        engine
        for engine, terms in (
            ("vasp", ("vasp", "outcar", "oszicar", "vasprun.xml", "doscar")),
            ("gaussian", ("gaussian",)),
            ("orca", ("orca",)),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    if (phonon_review or _vibration_stability_review(goal) or _optimized_conformer_review(goal)
            or _molecular_output_inventory(goal)):
        return engines, []
    if _gas_conformer_stability(goal) and re.search(
        r"日志|输出|已有.{0,10}结果|\b(?:logs?|outputs?|existing results?)\b", goal
    ):
        return engines, []
    context = bool(engines) or any(
        _goal_has_term(goal, term)
        for term in ("quantum chemistry", "quantum calculation", "量化计算", "量子化学")
    )
    analysis = bool(re.search(
        r"(?:输出|日志|结果)(?:文件)?中?\s*(?:取|读出|获取)|"
        r"\b(?:get|retrieve|report)\b.{0,60}\bfrom\b", goal,
    )) or any(
        _goal_has_term(goal, term)
        for term in (
            "analyze",
            "analyse",
            "analysis",
            "plot",
            "inspect",
            "check",
            "分析",
            "解析",
            "查看",
            "检查",
            "绘制",
            "展示",
            "看看",
            "看一下",
            "读取",
            "提取",
            "抽取",
            "extract",
            "read",
            "绘图",
        )
    )
    output = any(
        _goal_has_term(goal, term)
        for term in (
            "output",
            "outputs",
            "log",
            "logs",
            "results",
            "result",
            "outcar",
            "oszicar",
            "vasprun.xml",
            "doscar",
            "输出",
            "日志",
            "结果",
        )
    )
    observables = [
        name
        for name, terms in (
            ("dos", ("dos", "pdos", "doscar", "density of states", "态密度")),
            ("convergence", ("convergence", "收敛")),
        )
        if any(_goal_has_term(goal, term) for term in terms)
    ]
    return (engines if context and analysis and (output or observables) else None), observables


def _new_quantum_run_requested(goal: str) -> bool:
    # A request to inspect output "without running again" remains postprocessing.
    positive = re.sub(
        r"\bwithout\s+(?:recalculating|running|submitting)\b[^,.;]*|"
        r"\b(?:do not|don't|no need to)\s+(?:recalculate|calculate|run|submit)\b[^,.;]*|"
        r"(?:不需要|不必|不要|无需|不再|不)\s*(?:重新|再次)?(?:计算|运行|提交)[^,\uff0c。;\uff1b]*",
        "",
        _LAUNCH_HOLD.sub(" ", _EXCLUDED_RUN.sub(" ", goal)),
    )
    return bool(
        re.search(
            r"\b(?:calculate|recalculate|optimize|optimise|submit)\b|"
            r"\b(?:run|start|launch)\s+(?:(?:a|new)\s+)*(?:vasp|gaussian|orca|calculation)\b|"
            r"(?:重新|再次|新建)\s*(?:进行)?\s*(?:计算|优化)|"
            r"(?:运行|提交|启动|执行)\s*(?:新的?|一次)?\s*(?:vasp|gaussian|orca|计算)|"
            r"计算[^\uff0c。;\uff1b]*(?:并|然后)(?:分析|查看|绘制)",
            positive,
        )
    )


def _md_energy_analysis_requested(goal: str) -> bool:
    """Recognize output analysis without consuming an explicit new MD run."""
    edr = re.search(r"\.edr(?![a-z0-9_])", goal) is not None
    md_context = edr or any(
        _goal_has_term(goal, term) for term in ("gromacs", "molecular dynamics", "分子动力学")
    )
    energy = edr or any(
        _goal_has_term(goal, term) for term in ("energy", "potential", "能量", "势能")
    )
    analysis = any(
        _goal_has_term(goal, term)
        for term in ("analyze", "analyse", "analysis", "plot", "分析", "解析", "绘制")
    )
    return bool(md_context and energy and analysis)


def _new_md_run_requested(goal: str) -> bool:
    return (
        re.search(
            r"\bsimulate\b|\b(?:run|start|launch)\s+(?:(?:a|new|classical)\s+)*"
            r"(?:simulation|molecular dynamics|gromacs(?!\s+(?:energy|analysis)\b))\b|"
            r"(?:运行|启动|开展|进行|执行)\s*(?:新的?|一次|经典)?\s*"
            r"(?:分子动力学|模拟|gromacs(?!\s*(?:能量分析|势能分析|energy|analysis)))",
            _EXCLUDED_RUN.sub(" ", goal),
        )
        is not None
    )


def _goal_has_term(goal: str, term: str) -> bool:
    if term.isascii():
        return re.search(r"(?<![a-z0-9_])" + re.escape(term) + r"(?![a-z0-9_])", goal) is not None
    return term in goal


def _ambiguity_flags(classification: _GoalClassification) -> list[str]:
    if classification.research_task_kind != "ambiguous":
        return []
    if "requested_stages" in classification.target_system:
        return ["vasp_workflow_stage_conflict"]
    return [
        "target_system_missing",
        "target_property_missing",
        "research_task_kind_unclear",
    ]
