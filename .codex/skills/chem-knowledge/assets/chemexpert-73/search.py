"""Read-only standalone access to the Chem Compute catalogue."""
import argparse
import json
import sys
from pathlib import Path

from integration.offline.library_evidence import WARNING_KEYS
from integration.offline.library_store import ALIASES, KINDS, reader_root
from integration.offline.local_library import ACTIONS, MODES, search_library


def _requirements(text):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise argparse.ArgumentTypeError("同一个条件中不能重复字段名")
        return fields

    def invalid_number(value):
        raise argparse.ArgumentTypeError(f"条件中存在非有限数值 {value}")

    items = json.loads(text, object_pairs_hook=unique_fields, parse_constant=invalid_number)
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        raise argparse.ArgumentTypeError("请提供非空的 JSON 对象数组")
    return items


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="按主题、DOI、参数、结构和案例检索 Chem Compute 知识库")
    parser.add_argument("words", nargs="*")
    parser.add_argument("--id", "--source", dest="source", default="")
    parser.add_argument("--kind", choices=KINDS, default="all")
    parser.add_argument("--mode", choices=MODES, default="lexical")
    parser.add_argument("--action", choices=ACTIONS)
    parser.add_argument("--limit", "-n", type=int, default=5)
    parser.add_argument("--subject", default="")
    parser.add_argument("--state", default="available")
    parser.add_argument("--min-level", type=int, default=0)
    parser.add_argument("--other", default="")
    parser.add_argument(
        "--requirements", type=_requirements,
        help="trace、fields、evidence、corrections 或 hybrid 模式 workflow 的有序 JSON 条件列表",
    )
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--terms", action="store_true")
    options = vars(parser.parse_args())
    if options.pop("terms"):
        print(json.dumps(ALIASES, ensure_ascii=False, indent=2))
        return
    index = Path(__file__).resolve().parent / "integration" / "library.sqlite3"
    if not index.is_file():
        parser.error(f"缺少只读索引 {index}。按 chem-knowledge/SKILL.md 放置已授权的数据文件。")
    query = " ".join(options.pop("words"))
    listing = options.pop("list")
    structured = options.pop("json")
    if not options["action"]:
        options["action"] = "sources" if listing else "search" if query else "browse" if options["source"] else "status"
    try:
        with reader_root(index.parent.parent):
            data = search_library(query, **options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    brief = {"search", "get", "browse", "related", "review", "cases", "diagnose"}
    if structured or listing or data.get("action") not in brief or "hits" not in data:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    scope = "仅索引 · 未核对原件" if data.get("index_only") else "请核对原件"
    print(f"快照 {data['snapshot']} · {scope} · 仅供检索参考")
    if "case_diagnostic_index_unavailable" in data.get("gaps", []):
        print("缺少日志诊断索引。请核对原始输出。")
    elif not data["hits"]:
        print("当前条件没有匹配结果。")
    for item in data["hits"]:
        if "id" not in item:
            print(item)
            continue
        print(item["id"], item["title"], "·", item["subject"], "·", item["level_label"])
        if notices := [key for key in WARNING_KEYS if item.get(key)]:
            print("需复核 · 使用 --json 查看详情", *notices)
        if item.get("trace_query"):
            print("审阅笔记 · 原文位置请用 --action trace 回查", item["id"])
        print(item["locator"], item["excerpt"])
        print(item["file"], item.get("url",""), "\n")
    if data.get("next_offset") is not None:
        print(f"下一页请使用 --offset {data['next_offset']}")

if __name__ == "__main__":
    main()
