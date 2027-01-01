"""Installed skill navigation with and without a *synthetic* snapshot."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SKILLS = Path(__file__).resolve().parents[3] / ".codex/skills"
ASSETS = "chem-knowledge/assets/chemexpert-73"


@pytest.fixture
def guides(tmp_path):
    root = tmp_path / "installed/skills"
    for name in (
        "chem-knowledge/guide.py",
        f"{ASSETS}/guide.py",
        "chem-knowledge/SKILL.md",
        "chem-reaction-kinetics/references/workflows.md",
        *(
            f"{skill}/{path}"
            for skill in ("chem-electrocatalysis", "chem-reaction-kinetics")
            for path in ("SKILL.md", "references/decisions.md")
        ),
    ):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SKILLS / name, dest)

    def call(*args, nested=False, fail=False):
        target = root / (ASSETS if nested else "chem-knowledge") / "guide.py"
        run = subprocess.run(
            [sys.executable, "-I", "-B", str(target), *args, "--json"],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            check=False,
        )
        if fail:
            assert run.returncode == 2 and not run.stdout
            return run.stderr
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    return root, call


def test_absent_snapshot_only_navigates_installed_docs(guides):
    root, call = guides
    (hit,) = call("自由能校正", "--skill", "chem-electrocatalysis", "--limit", "1")
    assert hit["id"] == "EC05" and hit["source"] == "skill_decision"
    assert "evidence.json" in hit["notice"] and "非原始证据" in hit["notice"]
    section = call("--read", hit["id"], nested=True)
    assert section["text"] in (root / hit["path"]).read_text(encoding="utf-8")
    assert "evidence.json" in call("--source", "method:VASP.ENCUT@0", fail=True)
    assert "evidence.json" in call("--replay", "EC05", fail=True)
    assert "evidence.json" in call("--parameter", "MAX_SCF", fail=True)
    assert call("not_an_indexed_query") == []
    assert "Unknown skill" in call("--skill", "../", fail=True)


def test_present_snapshot_has_priority_and_duplicate_case_names_do_not_collide(guides):
    root, call = guides
    card = dict(title="Synthetic", skill="chem-electrocatalysis", text="only in fixture")
    (root / ASSETS / "evidence.json").write_text(json.dumps({"topics": {"EC05": card}}))
    assert call("--read", "EC05") == call("--read", "EC05", nested=True) == dict(id="EC05", **card)
    assert "Unknown topic" in call("--read", "KIN01", fail=True)
    hits = call("--examples", "--skill", "chem-knowledge", "isolated-offline")
    lookup = {hit["tool"]: hit["id"] for hit in hits}
    for name in ("design_kb_refresh", "design_kb_verify"):
        assert call("--example", lookup[name])["template"]["tool"] == name


@pytest.mark.parametrize(
    ("question", "case"),
    [
        ("从已回收静态和振动结果画自由能路径", "archived-static-path"),
        ("复用已保存的动力学覆盖度扫描", "recorded-sweep"),
    ],
)
def test_exact_example_only_on_demand(guides, question, case):
    root, call = guides
    (hit,) = call("--examples", question, "--limit", "1")
    assert hit["server"] == "compute" and hit["id"].endswith(":" + case)
    if case == "recorded-sweep":
        assert hit["template_kind"] == "recorded" and "usage" not in hit
        assert "snapshot token" in call("--example", hit["id"])["usage"]
    assert "template" not in hit and len(json.dumps(hit, ensure_ascii=False)) < 512
    source = (root / hit["path"]).read_text(encoding="utf-8").splitlines()
    assert f"mcp={hit['tool']} case={case}" in source[hit["line"] - 1]
    item = call("--example", hit["id"], nested=True)
    assert item["template"] == json.loads(
        "\n".join(source[hit["line"] : source.index("```", hit["line"])])
    )


def test_reference_and_unnamed_examples_remain_distinct(guides):
    root, call = guides
    skill = root / "chem-reaction-kinetics"
    for name, value in (("SKILL.md", 1), ("references/a.md", 2), ("references/b.md", 3)):
        (skill / name).write_text(
            "## Mini\n```json mcp=synthetic_local\n" + json.dumps({"value": value}) + "\n```\n"
        )
    items = call("--examples", "synthetic_local")
    assert len(items) == len({row["id"] for row in items}) == 3
    assert {call("--example", row["id"])["template"]["value"] for row in items} == {1, 2, 3}


def test_bundled_aliases_match_identifiers_only_in_example_search(guides):
    root, call = guides
    # Minimal installations without the optional reader still support literal lookups.
    assert call("--examples", "虚频") == []
    relative = Path(ASSETS) / "integration/offline/library_store.py"
    (root / relative.parent).mkdir(parents=True)
    shutil.copyfile(SKILLS / relative, root / relative)
    hit, = call("--examples", "虚频", "--limit", "1", nested=True)
    example = call("--example", hit["id"])
    assert "imaginary" in json.dumps(example["template"]) or "imaginary" in hit["id"]
    assert hit["source"] == "skill_example" and "非原始证据" in hit["notice"]
    # The full guide now has an actual reaction-order example. Check it,
    # then exercise the negative case against a near miss in the fixture.
    order, = call("--examples", "反应级数")
    assert order["id"].endswith(":local-activity-order")
    assert order["path"] == "chem-reaction-kinetics/references/workflows.md"
    (root / order["path"]).write_text(
        '## 反应速率\n```json mcp=reaction_rate\n{"reaction":"A"}\n```\n'
    )
    assert call("--examples", "反应速率")[0]["tool"] == "reaction_rate"
    assert call("--examples", "反应级数") == []
    assert call("--examples", "塔菲尔") == []
    assert not (root / ASSETS / "integration/library.sqlite3").exists()


def test_intent_map_is_a_bounded_entry_not_a_model_selection_benchmark():
    """Check the published handoff, not whether any particular LLM chooses it."""
    directory = SKILLS / "chem-real-compute-orchestration"
    index = (directory / "SKILL.md").read_text(encoding="utf-8").split("## 科学判断与证据")[0]
    assert len(index.encode()) < 6000
    intents = {
        "作业为什么还在排队": "chem-real-compute-orchestration",
        "放到桥位": "chem-scientific-modeling",
        "从 chk 续算": "chem-gaussian-real-compute-runbook",
        "gbw 能复用吗": "chem-orca",
        "要不要加 U": "vasp-calculation-brain",
        "检查 INCAR": "chem-vasp-real-compute-runbook",
        "轨迹平衡了吗": "chem-md-real-compute-runbook",
        "机器学习势还准吗": "chem-ml-real-compute-runbook",
        "限制电位": "chem-electrocatalysis",
        "稳态覆盖度": "chem-reaction-kinetics",
        "电荷转移": "chem-scientific-analysis",
        "能带和态密度画在一起": "chem-scientific-visualization",
        "手册原文": "chem-knowledge",
        "证据更可靠": "chem-scientific-review",
    }
    assert set(intents.values()) == {file.parent.name for file in SKILLS.glob("*/SKILL.md")}
    for question, name in intents.items():
        row, = (line for line in index.splitlines() if line.startswith("| ") and question in line)
        assert f"[{name}](../{name}/SKILL.md)" in row
        with (SKILLS / name / "SKILL.md").open(encoding="utf-8") as stream:
            assert next(stream).strip() == "---"
            assert next(stream).strip() == f"name: {name}"
            description = next(stream).removeprefix("description: ")
            assert any("一" <= c <= "鿿" for c in description)
            assert any("a" <= c <= "z" for c in description)
    assert "只翻译摘要" in index and "不凭“虚频”猜引擎" in index
    entry = (SKILLS / "chem-reaction-kinetics/SKILL.md").read_text(encoding="utf-8")
    assert len(entry.encode()) < 10000 and "](references/workflows.md)" in entry
