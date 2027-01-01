"""Find a decision or verify its exact citation against the bundled offline reader."""

# ruff: noqa: RUF001
import argparse
import hashlib
import json
import math
import re
import runpy
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def norm(s):
    return unicodedata.normalize("NFKC", s).lower().replace("\u2212", "-")


def terms(query):
    # Keep case IDs, chemical formulae and log words intact. Use adjacent pairs
    # only within long CJK sequences so free-form questions can find headings.
    words = re.findall(r"[a-z0-9_]+|[\u3400-\u9fff]+", norm(query))
    result = {}
    for w in words:
        if len(w) > 2 and w[0] >= "\u3400":
            for j in range(len(w) - 1):
                result[w[j : j + 2]] = 1
        result[w] = 4 if len(w) > 1 else 1
    for noise in ("怎么", "为什么", "什么", "怎样", "能否", "如何", "可以", "是否", "一个", "为什"):
        result.pop(noise, None)
    return result


def example_aliases(query):
    """Reuse only the shipped vocabulary, never a library database or a guessed translation."""
    vocabulary = ROOT / "integration/offline/library_store.py"
    if not re.search(r"[\u3400-\u9fff]", query) or not vocabulary.is_file():
        return {}
    names = runpy.run_path(str(vocabulary))["ALIASES"]
    hits = [term for term in names if term in query]
    return {term: norm(names[term]) for term in hits
            if not any(term != other and term in other for other in hits)}


def ranked(cards, query, skill="", task="", *, examples=False):
    words = terms(query)
    if examples:
        # A grammatical pair such as 上的 is not evidence for a subject.
        # Keep longer phrases intact for literal heading matches.
        words = {w: weight for w, weight in words.items() if len(w) > 2 or "的" not in w}
    if query and not words:
        return []
    aliases = example_aliases(query) if examples else {}
    if query.strip() in aliases:
        # A known concept alone ("反应级数") is not a search for every
        # generic bigram ("反应") in the catalog.
        words = {query.strip(): 4}
    matches = []
    for code, card in cards.items():
        if (skill and card["skill"] != skill) or (task and task not in card.get("tasks", [])):
            continue
        heading = norm(" ".join([code, card["title"], card["keywords"], card["field"]]))
        text = norm(card["text"])
        if examples and "usage" in card:
            text += " " + norm(card["usage"])
        score = 0
        if aliases:
            # Keep parameter names intact for literal searches. Only alias
            # matching treats separators inside tool/field identifiers as spaces.
            label = re.sub(r"[_-]", " ", heading)
            body = re.sub(r"[_-]", " ", text)
            for phrase in set(aliases.values()):
                pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
                score += 10 if re.search(pattern, label) else 2 * int(bool(re.search(pattern, body)))
        if (
            query
            and ":" in query
            and any(norm(ref).split("@")[0] == norm(query).split("@")[0] for ref in card["refs"])
        ):
            score = 10000
        for word, weight in words.items():
            if word[0].isascii():
                pattern = r"(?<![a-z0-9_])" + re.escape(word) + r"(?![a-z0-9_])"
                boost = 5 if re.search(pattern, heading) else int(bool(re.search(pattern, text)))
            else:
                boost = 5 if word in heading else int(word in text)
            if word.isascii() and word in norm(card["keywords"]).split():
                boost += 1
            if word == norm(card["field"]):
                boost += 2
            score += weight * boost
        if score or not query:
            if norm(query) == code.lower():
                score += 10000
            matches.append((code, score))
    matches.sort(key=lambda row: -row[1])
    return [key for key, _ in matches]


def reaction(ledger, identifier):
    """Recompute from the signed ledger without substituting a missing activation energy."""
    if identifier not in ledger["reactions"] or ledger["snapshot"] != 73:
        raise ValueError("Unknown reaction: " + identifier)
    item = ledger["reactions"][identifier]
    if not item["terms"]:
        raise ValueError("Missing reaction terms: " + identifier)
    details = []
    for role, factor, uid in item["terms"]:
        asset = ledger["structures"][uid]
        details.append(
            dict(
                role=role,
                coefficient=factor,
                id="structure:" + uid,
                contribution_eV=asset["energy_eV"] * factor,
                **asset,
            )
        )
    delta = math.fsum(row["contribution_eV"] for row in details)
    if not (abs(delta - item["delta_eV"]) <= 1e-8 and abs(delta - item["reported_eV"]) <= 1e-5):
        raise ValueError("Reaction energy mismatch: " + identifier)
    notes = {
        "image endpoints": "按帧序取末帧减首帧。离散最高点不能代替已验证的鞍点。",
        "single multi-adsorbate cell": "产物结构已包含全部吸附物，终板只计一次。平均值与增量见 LIB11。",
        "signed coefficients": "系数为产物减反应物，反应物内的负数移项后为正。",
    }
    if item["basis"] == "image endpoints":
        if len(details) < 2 or abs(
            details[-1]["energy_eV"] - details[0]["energy_eV"] - delta
        ) > 1e-8:
            raise ValueError("Image endpoint energy mismatch: " + identifier)
        maximum = max(t["energy_eV"] for t in details) - details[0]["energy_eV"]
        if not (
            abs(maximum - item["image_max_eV"]) <= 1e-8
            and (item["activation_eV"] is None or abs(maximum - item["activation_eV"]) <= 1e-5)
        ):
            raise ValueError("Image energy mismatch: " + identifier)
        for term in details:
            term["relative_eV"] = term["energy_eV"] - details[0]["energy_eV"]
    return dict(
        item,
        id=identifier,
        snapshot=ledger["snapshot"],
        terms=details,
        delta_eV=delta,
        interpretation=notes[item["basis"]],
        residual_eV=delta - item["reported_eV"],
    )


def display_reaction(row):
    print(row["id"], row["title"])
    print(row["source"], row["doi"] or "", row["engine"], row["functional"])
    print(row["basis"], row["interpretation"])
    for r in row["terms"]:
        rel = f"  相对首帧 {r['relative_eV']:+.9f}" if "relative_eV" in r else ""
        print(f"{r['role']:12} {r['coefficient']:+g} × {r['energy_eV']:.11f} eV{rel}  {r['id']}")
    print(f"ΔE = {row['delta_eV']:+.11f} eV   复算减来源 {row['residual_eV']:+.3g} eV")
    if row["image_max_eV"] is not None:
        print(f"离散最高点相对首帧 {row['image_max_eV']:.9f} eV")
    barrier = row["activation_eV"]
    print("来源未填活化能。" if barrier is None else f"来源活化能 {barrier:.9f} eV")
    if row.get("same_title"):
        print("同名记录须核对参照和构型", *row["same_title"])
    print("只核对电子能加和。使用 --json 可读取原计量、结构指纹和文件散列。")


def read_table(search, record, position, snapshot, fp, location):
    """Read the full table through the same offline API, preserving all columns."""
    rows = []
    offset = 0
    while True:
        page = search(
            record, action="tables", mode="lexical", part=position, offset=offset, limit=10
        )
        if (
            page.get("snapshot") != snapshot
            or page.get("fingerprint") != fp
            or page.get("id") != record
            or not page.get("hits")
            or page["table"]["ordinal"] != position
        ):
            raise ValueError("Unverified table: " + record)
        rows.extend(row["cells"] for row in page["hits"])
        offset = page.get("next_offset")
        if offset is None:
            break
        if offset != len(rows) or offset >= location["rows"]:
            raise ValueError("Invalid table offset: " + record)
    table = page["table"]
    data = json.dumps([table["headers"], rows], ensure_ascii=False)
    if (
        len(rows) != location["rows"]
        or hashlib.sha256(data.encode()).hexdigest() != location["table_sha256"]
    ):
        raise ValueError("Changed table: " + record)
    return {**table, "rows": rows}


def lookup(index, key):
    from integration.offline.library_store import reader_root

    with reader_root(ROOT):
        return _lookup(index, key)


def _lookup(index, key):
    location = index["locations"].get(key)
    candidate = next((r for r in index.get("settings", []) if r["ref"] == key), None)
    parameter = index.get("parameters", {}).get(key)
    if not location and not candidate and not parameter:
        raise ValueError("Unknown citation: " + key)
    record, part = key.rsplit("@", 1)
    info = index["sources"].get(record)
    if not part.isdecimal() and (not location or not info or not info.get("fingerprint")):
        raise ValueError("Unverified source: " + key)
    from integration.offline.local_library import search_library

    position = int(part) if part.isdecimal() else 0
    result = search_library(record, action="evidence", mode="lexical", part=position)
    if result.get("snapshot") != index["snapshot"] or len(result.get("hits", [])) != 1:
        raise ValueError("Snapshot or record unavailable: " + key)
    hit = result["hits"][0]
    if (
        hit["id"] != record
        or hit["part"] != position
        or hit.get("state") != "available"
        or hit.get("original_status") != "not_bundled"
        or (
            parameter
            and (not parameter.get("source_hash") or hit.get("source_hash") != parameter["source_hash"])
        )
        or (
            info
            and any(hit.get(k) != info.get(k) for k in ("fingerprint", "sha256", "member_sha256"))
        )
    ):
        raise ValueError("Unverified source: " + key)
    # Keep review warnings and the exact passage ID, without duplicating the excerpt.
    hit.pop("spans")
    hit.pop("spans_truncated")
    if part.isdecimal():
        digest = hashlib.sha256(hit["excerpt"].encode()).hexdigest()
        if any(digest != x["text_sha256"] for x in (location, candidate, parameter) if x):
            raise ValueError("Changed passage: " + key)
    else:
        # Do not substitute the first indexed passage for an unbundled archive member.
        for name in ("excerpt", "part", "parts", "passage_id"):
            hit.pop(name, None)
        hit["locator"] = location["locator"]
        if part.startswith("T"):
            hit["table"] = read_table(
                search_library,
                record,
                int(part[1:]),
                index["snapshot"],
                info["fingerprint"],
                location,
            )
    if candidate:
        hit["candidate_only"] = candidate
    if parameter:
        hit["method_context"] = {k: v for k, v in parameter.items() if k != "description"}
    if record in index.get("highlights", {}):
        hit["extracted"] = index["highlights"][record]
    return dict(
        citation=key,
        snapshot=index["snapshot"],
        record=hit,
        evidence_ceiling=result["evidence_ceiling"],
        authorizes_execution=result["authorizes_execution"],
        answer_verified=result["answer_verified"],
    )


def extracted(data, query, limit):
    """Resolve alternative IDs first. Never duplicate a diagnostic in text search."""
    q = query.strip()
    if not q:
        raise ValueError("请提供记录号或检索词")
    key = data["aliases"].get(q, q)
    sections = ("logs", "tests", "labels")
    for section in sections:
        if key in data[section]:
            return [dict(id=q, canonical=key, section=section, **data[section][key])]
    if q.startswith(("case:", "test:", "diagnostic:")):
        raise ValueError("本次提取未包含该记录。可用 search.py 查独立索引。")
    hits = []
    words = norm(q).split()
    for section in sections:
        for uid, item in data[section].items():
            text = norm(
                " ".join(
                    [
                        uid,
                        item.get("name", ""),
                        item.get("member", ""),
                        item.get("engine", ""),
                        item.get("locator", ""),
                        item.get("file", ""),
                        *(s for _, s in item.get("hits", [])),
                    ]
                )
            )
            if all(word in text for word in words):
                hits.append(dict(id=uid, section=section, **item))
                if len(hits) >= limit:
                    return hits
    return hits


def parameter_matches(parameters, query):
    words = norm(query).split()
    if not words:
        return []
    result = []
    for key, row in parameters.items():
        name = norm(row["title"])
        haystack = norm(" ".join([key, row["program"], name]))
        if all(w in haystack for w in words):
            result.append((int(name.rsplit(".", 1)[-1] not in words), len(name), key))
    return [dict(ref=key, **parameters[key]) for _, _, key in sorted(result)]


def skill_sections(examples, selected):
    """Read published skill markdown, never project files or external evidence."""
    skills = ROOT.parents[2]
    paths = ("SKILL.md", "references/*.md") if examples else ("references/decisions.md",)
    cards = {}
    for source in (file for path in paths for file in sorted(skills.glob("*/" + path))):
        relative = source.relative_to(skills)
        skill = relative.parts[0]
        if selected and selected != skill:
            continue
        if (not skill.startswith(("chem-", "vasp-")) or source.resolve() != source
                or not (skills / skill / "SKILL.md").is_file()):
            continue
        text = source.read_text(encoding="utf-8")
        if examples:
            if "```json mcp=" not in text:
                continue
            heading = ""
            pattern = r"^#{1,5} (.+?)$|^```json mcp=(\S+)(?: case=(\S+))?\n([\s\S]*?)^```$"
            for item in re.finditer(pattern, text, re.MULTILINE):
                if item[1]:
                    heading = item[1]
                    continue
                name, case, payload = item[2], item[3] or "@default", item[4]
                try:
                    content = json.loads(payload)
                except ValueError:
                    continue
                if not isinstance(content, dict):
                    continue
                code = f"{skill}:{name}:{case}"
                # Kinetics moved its entry examples intact. Keep existing IDs
                # unless another document already owns that exact example.
                moved = relative.as_posix() == "chem-reaction-kinetics/references/workflows.md"
                if source.name != "SKILL.md" and (not moved or code in cards):
                    code += f":{source.name}"
                # A bare domain payload is not a direct compute tool. Resolve its
                # route from this session's catalog, never from a guessed prefix.
                server = "compute" if name.startswith("chem_compute_") else None
                if content.get("tool") == name and "server" in content:
                    server = content["server"]
                # Only report author-declared roles. A JSON object and a valid
                # route do not establish that a complete network was supplied.
                lead = text[:item.start()].rstrip().rsplit("\n", 1)[-1]
                role = re.fullmatch(r"\*\*(Fragment|Fixture|Recorded):\*\* (.+)", lead)
                usage = dict(template_kind=role[1].lower(), usage=role[2]) if role else {}
                cards[code] = dict(
                    **usage,
                    skill=skill, title=heading, keywords=f"{name} {case}", field=case, refs=[],
                    tool=name, server=server, text=payload,
                    path=str(relative), line=text.count("\n", 0, item.start()) + 1,
                )
        else:
            titles = list(re.finditer(r"^## ([A-Z]+[0-9]+) · (.+)$", text, re.MULTILINE))
            for i, item in enumerate(titles):
                body = text[item.end():titles[i+1].start() if i+1 < len(titles) else None].strip()
                words = re.search(r"^检索词：(.+)$", body, re.MULTILINE)
                cards[item[1]] = dict(
                    skill=skill, title=item[2], keywords=words[1] if words else "", field=skill,
                    text=body, refs=[], path=str(relative), line=text.count("\n", 0, item.start()) + 1,
                )
    return cards


def navigate(args, parser):
    """Topic pointers and opt-in example retrieval, not a replacement for snapshot evidence."""
    examples = args.examples or args.example is not None
    if (args.limit < 1 or ((args.example or args.read or args.list) and args.query)
            or args.task or args.example == "" or (args.read and args.skill)):
        parser.error("Select a single action and a positive limit; task metadata needs evidence.json")
    selected = args.skill or (args.example or "").partition(":")[0]
    cards = skill_sections(examples, selected)
    if args.skill and not cards:
        parser.error("Unknown skill or no matching skill sections")
    target = args.example if examples else (args.read or "").upper()
    if target and target not in cards:
        parser.error("Unknown skill section: " + target)
    keys = [target] if target else ranked(cards, " ".join(args.query), args.skill, examples=examples)
    missing = not (ROOT / "evidence.json").is_file()
    note = "Skill 导航，非原始证据。" + (" 缺少本机资料 evidence.json。" if missing else "")
    items = []
    for key in keys if args.list else keys[:args.limit]:
        card = cards[key]
        row = {k: card[k] for k in ("skill", "title", "path", "line", "tool", "server") if k in card}
        if "template_kind" in card:
            row["template_kind"] = card["template_kind"]
            if target:
                row["usage"] = card["usage"]
        row.update(id=key, source="skill_example" if examples else "skill_decision", notice=note)
        if target:
            if examples:
                row["template"] = json.loads(card["text"])
                route = (dict(server=row["server"], tool=row["tool"], detail="input") if row["server"]
                         else dict(query=row["tool"], detail="index"))
                row["next_call"] = dict(tool="chem_compute_list_tools", arguments=route)
                if row.get("template_kind") == "recorded":
                    prefix = ["arguments"] if "arguments" in row["template"] else []
                    path = [*prefix, "task", "snapshot_page", "inspect"]
                    selection = row["template"]
                    for part in path:
                        selection = selection.get(part) if isinstance(selection, dict) else None
                    for field in ("kinetic_sweep", "kinetic_channel"):
                        if isinstance(selection, dict) and isinstance(selection.get(field), dict):
                            row["schema_path"] = [*path, field]
                            row["schema_call"] = dict(
                                tool="chem_compute_campaign_plan_followups",
                                arguments={"task": {"task_family": "bridge_batch", "schema": field}},
                            )
                            break
            else:
                row["text"] = card["text"]
        items.append(row)
    if args.json:
        if not items and missing:
            print(note, file=sys.stderr)
        print(json.dumps(items[0] if target else items, ensure_ascii=False))
    else:
        print(note)
        for row in items:
            print(f"{row['id']}  {row['title']}  [{row['path']}:{row['line']}]", row.get("tool", ""),
                  row.get("template_kind", ""))
            if "usage" in row:
                print(row["usage"])
            if "schema_call" in row:
                print("schema_call:", json.dumps(row["schema_call"]), "selection:", ".".join(row["schema_path"]))
            if target:
                print(json.dumps(row["template"], ensure_ascii=False, indent=2) if examples else row["text"])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="按题目、报错或来源编号查阅科研指南")
    parser.add_argument("query", nargs="*")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--read", metavar="ID")
    group.add_argument("--source", metavar="ID@PART")
    group.add_argument(
        "--parameter", metavar="NAME", help="按程序和名称查手册参数或接口，名称间用空格"
    )
    group.add_argument(
        "--extract", metavar="ID_OR_TEXT", help="查原件标志行、上游测试断言位置或氮还原字段"
    )
    group.add_argument(
        "--settings",
        action="store_true",
        help="列出同时匹配 VASP 截断能、真空层和力判据的方法段候选",
    )
    group.add_argument("--reaction", metavar="ID", help="按完整反应编号逐项复算电子能")
    group.add_argument("--replay", metavar="ID", help="查看构建时复核的量和读数")
    group.add_argument("--list", action="store_true")
    group.add_argument("--examples", action="store_true", help="按标题、参数或工具名查已安装的 MCP 示例")
    group.add_argument("--example", metavar="SKILL:TOOL:CASE", help="只读取一个 MCP 示例，不执行")
    parser.add_argument("--skill")
    parser.add_argument("--task", help="按六类研究任务筛选")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    snapshot_only = (args.source or args.replay or args.reaction or args.settings or args.task
                     or args.extract is not None or args.parameter is not None)
    if args.examples or args.example is not None or (
        not snapshot_only and not (ROOT / "evidence.json").is_file()
        and (args.query or args.read or args.skill or args.list)
    ):
        navigate(args, parser)
        return
    required = ["evidence.json"]
    if args.extract is not None:
        required.append("extracts.json")
    if args.replay:
        required.append("replay.json")
    if args.reaction:
        required.append("reactions.json")
    for name in required:
        if not (ROOT / name).is_file():
            parser.error(f"缺少本机资料 {ROOT / name}。按 chem-knowledge/SKILL.md 放置已授权的数据文件。")
    index = json.loads((ROOT / "evidence.json").read_text("utf8"))
    cards = index["topics"]
    exact = (
        args.source
        or args.read
        or args.replay
        or args.reaction
        or args.extract is not None
        or args.parameter is not None
        or args.settings
    )
    if (
        args.limit < 1
        or ((exact or args.list) and args.query)
        or (exact and (args.task or args.skill))
    ):
        parser.error("Select a single action and a positive limit")
    if args.skill and args.skill not in {x["skill"] for x in cards.values()}:
        parser.error("Unknown skill")
    if args.task and args.task not in index["tasks"]:
        parser.error("Unknown task. " + " / ".join(index["tasks"]))
    if args.parameter is not None:
        rows = parameter_matches(index["parameters"], args.parameter)[: args.limit]
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2))
        else:
            print("自动摘录，Usage 为示例。请对照实际版本、输入和输出。")
            if not rows:
                print("未命中。请用 search.py 继续检索。")
            for row in rows:
                print(row["ref"], row.get("manual_ref", row.get("manual", "未匹配同散列手册")))
                print(
                    row.get("declaration", row["description"])
                    .replace(" Usage:", "\nUsage:")
                    .replace(" Lone keyword:", "\nLone keyword:")
                )
        return
    if args.settings:
        if args.json:
            print(json.dumps(index["settings"], ensure_ascii=False, indent=2))
        else:
            print("论文候选段落 · 仅供回查，请用 --source 查看条件。")
            print("原文定位\t截断能(eV)\t真空(Å)\t力(eV/Å)")
            for r in index["settings"]:
                print(f"{r['ref']}\t{r['cutoff_eV']:g}\t{r['vacuum_A']:g}\t{r['force_eV_A']:g}")
        return
    if args.extract is not None:
        data = json.loads((ROOT / "extracts.json").read_text("utf8"))
        if data["snapshot"] != index["snapshot"]:
            parser.error("快照不一致")
        try:
            rows = extracted(data, args.extract, args.limit)
        except ValueError as exc:
            parser.error(str(exc))
        if not args.json:
            print("日志仅列各标志的末次命中，测试仅列静态断言位置。来源字段未独立证明收敛。")
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if args.replay:
        key = args.replay.upper()
        items = json.loads((ROOT / "replay.json").read_text("utf8"))
        if key not in items:
            parser.error("No archived measurement for " + key)
        print(json.dumps({key: items[key]}, ensure_ascii=False, indent=2))
        return
    if args.reaction:
        try:
            data = reaction(json.loads((ROOT / "reactions.json").read_text("utf8")), args.reaction)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            display_reaction(data)
        return
    if args.source:
        try:
            data = lookup(index, args.source)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.read:
        key = args.read.upper()
        if key not in cards:
            parser.error("Unknown topic ID")
        row = cards[key]
        print(
            json.dumps(dict(id=key, **row), ensure_ascii=False, indent=2)
            if args.json
            else f"{key} · {row['title']}\n\n{row['text']}\n"
        )
        return
    if not args.query and not args.list and not args.skill and not args.task:
        parser.print_help()
        return
    ids = ranked(cards, " ".join(args.query).strip(), args.skill, args.task)
    if not args.list:
        ids = ids[: args.limit]
    results = [dict(id=k, title=cards[k]["title"], skill=cards[k]["skill"]) for k in ids]
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    elif not results:
        print("指南没有匹配项。请用 search.py --mode lexical 回到完整索引。")
    else:
        for r in results:
            print(f"{r['id']}  {r['title']}  [{r['skill']}]")


if __name__ == "__main__":
    main()
