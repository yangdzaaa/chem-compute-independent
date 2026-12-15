"""Read-only standalone access to the Chem Compute catalogue."""
import argparse
import json
import os
import sys
from pathlib import Path

from integration.offline.library_store import ALIASES, KINDS
from integration.offline.local_library import ACTIONS, MODES, search_library


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.environ["CHEM_COMPUTE_KNOWLEDGE_ROOT"] = str(Path(__file__).resolve().parent)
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
    parser.add_argument("--requirements", default=None, type=json.loads, help="trace、fields、evidence 或 corrections 查询的有序 JSON 条件列表")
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
        data = search_library(query, **options)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if structured or data.get("action") in ("fields","evidence","corrections","trace") or "hits" not in data or listing or data["action"] in ("workflow","quality","science","compare","assertions","explore","duplicates","conflicts","sections","tables","citations","formulas"):
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if not data["hits"]:
        print("当前条件没有匹配结果。")
    for item in data["hits"]:
        if "id" not in item:
            print(item)
            continue
        print(item["id"], item["title"], "·", item["subject"], "·", item["level_label"])
        print(item["locator"], item["excerpt"])
        print(item["file"], item.get("url",""), "\n")

if __name__ == "__main__":
    main()
