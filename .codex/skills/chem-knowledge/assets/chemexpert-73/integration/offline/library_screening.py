"""Check proposed wording against identified review sources. Never approve an answer.

The structural checks follow versions and mapped rows. Wording checks are narrow
Chinese/English heuristics, not entailment tests. They only request another look.
"""

# ruff: noqa: RUF001
from __future__ import annotations

import re

from .library_evidence import _screens
from .library_fields import MAX_REQUIREMENTS
from .library_readings import check_readings, validate_readings
from .library_store import digest, normalized, packed

MAX_LOCATIONS = 12
MAX_QUESTION = 512
MAX_ANSWER = 2048


def location_id(result, record, hit):
    """A row anchor alone can survive a revision of the referencing review."""
    return digest(
        packed(
            [
                result["base"],
                result["snapshot"],
                record["id"],
                record["fp"],
                hit["id"],
                hit["fingerprint"],
                hit["role"],
                hit["type"],
                hit.get("passage_id") or hit["anchor"],
            ]
        )
    )


def validate_drafts(requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= MAX_REQUIREMENTS:
        raise ValueError("expected 1 to 32 trace requirements")
    for item in requests:
        if not isinstance(item, dict) or set(item) - {"readings", "calculation"} != {
            "location_ids",
            "question",
            "answer",
        }:
            raise ValueError("trace requires location_ids, question and answer")
        for name, size in (("question", MAX_QUESTION), ("answer", MAX_ANSWER)):
            value = item[name]
            if not isinstance(value, str) or not value.strip() or len(value) > size:
                raise ValueError("invalid trace " + name)
        ids = item["location_ids"]
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= MAX_LOCATIONS
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("expected 1 to 12 distinct location IDs")
        if "readings" in item or "calculation" in item:
            validate_readings(item)


def _source_text(hit):
    if hit["type"] == "indexed_passage":
        return hit["excerpt"]
    table = hit["table"]
    return packed(
        [table.get("caption"), table.get("headers"), table.get("footnotes"), hit["cells"]]
    )


def _missing_replacements(selected):
    """A cited row in the replacement table must refer to the same full row label."""
    tables = [s for s in selected if s["type"] == "table_row"]
    cited = {
        (s["id"], s["fingerprint"], s["ordinal"], packed(s["cells"][0]))
        for s in tables
        if s["cells"] and str(s["cells"][0]).strip()
    }
    missing = []
    for h in tables:
        for correction in h["table"].get("replacement_tables", []):
            if (
                not h["cells"]
                or (
                    correction["id"],
                    correction["fingerprint"],
                    correction["part"],
                    packed(h["cells"][0]),
                )
                not in cited
            ):
                missing.append(h["location_id"])
                break
    return missing


def _wording(question, answer, excerpt, review_flags):
    """Surface potentially unsupported generalizations. Require a relevant context."""
    q, a, text = (normalized(v).lower() for v in (question, answer, excerpt))
    # Keep negation inside the same clause. An assertion can follow a disclaimer.
    clauses = [s.strip() for s in re.split(r"[,;。.!?！？\n](?!\d)", a) if s.strip()]

    def asserts(pattern):
        for clause in clauses:
            m = re.search(pattern, clause)
            if m and not re.search(
                r"不应|不能|不宜|不可|不足以|未必|不一定|无法|没有|尚未|并非|不代表|不等于|不意味着|"
                r"并不|不保证|难以|不$|未$|\b(?:not|never|cannot|can't|doesn't|isn't)\b",
                clause[: m.start()],
            ):
                return True
        return False

    if "cited_reference_notice" in review_flags and (
        asserts(
            r"不影响.{0,16}(?:主体|原文|文章|研究|有效性|结论)|"
            r"(?:主体|本文|原文|本身|研究).{0,12}(?:被撤回|已撤稿|未受影响|不受影响)|"
            r"(?:host|citing|original) (?:study|paper|article) (?:is|was) (?:unaffected|retracted)"
        )
        or asserts(r"(?:has )?no (?:effect|impact) on the (?:host|citing)")
    ):
        yield (
            "notice_scope_overreach",
            "区分被引文献与引用它的论文。对主体结论的影响需要沿具体引用核查。",
        )

    if (
        re.search(r"平衡常数|k[_ ]?eq|equilibrium constant", q + " " + a)
        and re.search(r"holding constant|fixed|kept constant|保持.{0,8}不变|恒定", text)
        and asserts(
            r"(?:验证|证明|证实|确认|保证)(?:了|过|该|这|其)|\b(?:proves?|verifie[sd]|confirms?)\b"
        )
    ):
        yield (
            "constraint_as_verification",
            "方法约束不能证明实现符合。逐对核实扰动前后的正逆速率常数比及容差。",
        )

    if (
        re.search(r"真空|vacuum", q + " " + a)
        and re.search(r"vacuum\s*=|for example|示例", text)
        and asserts(
            r"(?:建议|至少|通常|一般|下限|不低于|应设|需要|必须).{0,23}\d+(?:\.\d+)?\s*(?:å|埃|nm|纳米)|"
            r"(?:at least|minimum|typically|should use|recommend).{0,25}\d+(?:\.\d+)?\s*(?:å|nm|angstrom)"
        )
    ):
        yield (
            "example_as_threshold",
            "构建示例不能给出通用下限。分别报告几何留空和目标物理量的收敛测试。",
        )

    if (
        re.search(r"平滑|smoothing|savitzky", q + " " + text)
        and re.search(r"采样|间隔|步长|间距|sampling|spacing", q + " " + a)
        and asserts(
            r"(?:间距|间隔|步长|采样).{0,10}(?:不影响|无关|不会影响)|"
            r"(?:相同|一样|相等)的?(?:电位|时间)?(?:宽度|跨度)|"
            r"same (?:voltage |time )?(?:width|span)|independent of (?:the )?(?:sample |sampling )?(?:spacing|interval)"
        )
    ):
        yield (
            "sample_count_as_span",
            "沿单调段取窗口首尾坐标之差。均匀采样时 N 个样本跨 N−1 个间隔。",
        )

    if (
        re.search(r"原子参照|原子参考|atomic reference|atomization", q + " " + text)
        and asserts(r"抵消|不影响.{0,12}能差|cancel(?:s|led)?\b")
        and not re.search(
            r"原子数|计量|配平|同组成|组成相同|相同组成|分子式相同|守恒|"
            r"balanced|stoichiometr|same (?:formula|composition)|atom counts",
            a,
        )
    ):
        yield "cancellation_without_balance", "核对每种元素的净原子数和参照约定，再判断能否抵消。"

    if (
        re.search(r"交叉验证|数据泄漏|data leakage|cross.validation", q + " " + text)
        and asserts(
            r"(?:导致|必然|一定|会).{0,12}(?:分数|得分|表现).{0,6}(?:升高|偏高|高估|提高|更差)|"
            r"(?:will|always) (?:inflate|overestimate|increase) (?:the )?(?:scores?|performance)"
        )
        and not re.search(r"可能|风险|或许|有时|may |can |risk ", a)
    ):
        yield (
            "leakage_outcome_assumed",
            "区分数据泄漏风险与实测偏差。用相同划分和折内拟合进行对照。",
        )

    if (
        re.search(r"(?:随机种子|random seeds?)", text)
        and re.search(r"标准差|standard deviation", text)
        and asserts(
            r"(?:独立|不同|多次|次|跨).{0,5}(?:数据划分|数据集划分|划分间)|"
            r"(?:across|different|independent).{0,15}(?:data )?splits"
        )
        and not re.search(r"(?:multiple|different|independent) (?:data )?splits|多次划分", text)
    ):
        yield (
            "run_as_split",
            "核对重复的是模型训练还是数据划分。随机种子不同不能证明重新划分了样本。",
        )

    if (
        re.search(r"独立样本|independent samples?", q + " " + a)
        and re.search(r"帧|轨迹|相关|frames?|trajectory|correlation", q)
        and asserts(
            r"可(?:以)?(?:直接)?(?:用|按|采用).{0,10}独立样本|"
            r"can (?:use|assume).{0,12}independent samples?"
        )
        and not re.search(r"若|只要|前提|经验证|\bif\b|provided", a)
    ):
        yield (
            "independence_not_established",
            "检查时间相关性、分块误差和有效样本数。帧数不能证明独立。",
        )


def _case_observation(db, hit):
    from . import library_science

    trace = (
        library_science.detail(db, hit["fingerprint"])
        .get("source_audit", {})
        .get("checks", {})
        .get("case_trace")
    )
    if not trace:
        return {}
    return {
        k: trace[k]
        for k in ("archive_sha256", "prior_relaxation", "eligible_for_force_validation", "jobs")
        if k in trace
    }


def _screen(db, view, req, locations, review, issues):
    ids = req["location_ids"]
    result = dict(draft_id=digest(packed(req)), answer_verified=False, location_ids=ids)
    unknown = [k for k in ids if k not in locations]
    if unknown:
        return dict(result, status="unknown_location", unknown=unknown, findings=[])
    selected = [locations[k] for k in ids]
    question, answer = req["question"], req["answer"]
    source = "\n".join(_source_text(h) for h in selected)
    findings = []

    def flag(code, reason, **details):
        findings.append(dict(code=code, reason=reason, **details))

    result["numeric_scope"] = "not_requested"
    if "readings" in req:
        result["numeric_scope"] = "declared_values_only"
        result.update(check_readings(view, req, locations))
        for index, reading in enumerate(result["readings"], 1):
            if reading["status"] != "matches":
                flag(
                    "table_reading_requires_check",
                    "核对行名、完整表头、单元格原文及指定分量。",
                    reading=index,
                    status=reading["status"],
                )
        if "calculation" in result and result["calculation"]["status"] != "matches":
            flag(
                "calculation_requires_check",
                "用原表数值核算差值和方向，检查分母、单位及舍入。",
                status=result["calculation"]["status"],
            )
    if issues:
        flag("incomplete_trace", "部分关联无法复核。检查 issues 和来源版本。")
    excluded = [h["location_id"] for h in selected if h.get("excluded_by")]
    if excluded:
        flag("excluded_row", "所选行已有排除通知，不能用于排序。", affected=excluded)
    if missing := _missing_replacements(selected):
        flag(
            "missing_corrected_row",
            "存在对应更正表。按行名和表头用 corrections 核对两个版本。",
            affected=missing,
        )
    for hit in selected:
        if (
            hit["kind"] in {"case", "diagnostic"}
            and hit["type"] == "indexed_passage"
            and len(hit["excerpt"].strip()) < 16
        ):
            flag(
                "insufficient_case_excerpt",
                "索引短标签不足以证明计算结果。沿记录查任务输出与检查项。",
                affected=[hit["location_id"]],
                query_args=dict(action="get", query=hit["id"]),
                case_checks=_case_observation(db, hit),
            )
    for code in _screens(req, source, question + "\n" + source):
        flag(code, "复核统计量定义、偏差方向和计算公式。")
    for code, reason in _wording(question, answer, source, review["review_flags"]):
        flag(code, reason)
    return dict(
        result,
        status="needs_review" if findings or review["review_flags"] else "not_flagged",
        findings=findings,
        source_flags=review["review_flags"],
        sources=[
            dict(
                id=h["id"], fingerprint=h["fingerprint"], type=h["type"], query_args=h["query_args"]
            )
            for h in selected
        ],
    )


def screen_drafts(db, view, requests, hits, review, issues):
    """Match across pages of one filtered trace. Never echo user drafts in the response."""
    locations = {h["location_id"]: h for h in hits}
    if len(locations) != len(hits):
        raise ValueError("ambiguous trace locations")
    return [_screen(db, view, req, locations, review, issues) for req in requests]
