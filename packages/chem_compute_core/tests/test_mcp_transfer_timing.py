"""Replay collection receipts, including a genuine concurrent read with injected local transport."""

import json
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from _mcp_router_helpers import load_mcp_module


@pytest.mark.skipif(os.name != "posix", reason="Uses local Bash for the generated read guard")
def test_concurrent_plans_and_partial_retry(tmp_path, monkeypatch):
    plan = load_mcp_module("mcp_transfer_plan")
    timing = load_mcp_module("mcp_transfer_timing")
    source, dest = tmp_path / "source", tmp_path / "received"
    source.mkdir()
    dest.mkdir()
    monkeypatch.setenv("CHEM_REMOTE_PROJECT_ROOTS", json.dumps({"fixture": str(source)}))
    for name in ("OUTCAR", "vasprun.xml"):
        (source / name).write_bytes(b"verified file")
    together = Barrier(2)
    offsets = []

    def probe(**kw):
        read = subprocess.run(
            shlex.split(kw["remote_command"]), check=True, capture_output=True, text=True
        )
        return dict(status="completed", stdout=read.stdout)

    def fetch(**kw):
        staged = Path(kw["expected_outputs"][0])
        data = (source / staged.name).read_bytes()
        offset = staged.stat().st_size if staged.exists() else 0
        if not offset:
            together.wait(timeout=10)
        if staged.name == "vasprun.xml":
            offsets.append(offset)
            if not offset:
                staged.write_bytes(data[:4])
                raise TimeoutError
        with staged.open("ab") as handle:
            handle.write(data[offset:])
        return dict(status="completed")

    def collect(name):
        return plan.collect_transfer_plan(
            dict(
                target="fixture",
                remote_root=str(source),
                remote_path=str(source),
                allowed_local_root=str(dest),
                local_path=".",
                files=[name],
            ),
            process_executor=fetch,
            remote_executor=probe,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        other, partial = pool.map(collect, ["OUTCAR", "vasprun.xml"])
        assert other["status"] == "completed" and partial["status"] == "partial"
    done = collect("vasprun.xml")
    assert done["status"] == "completed" and offsets == [0, 4]
    calls = {
        name: row["transfer_summary"]
        for name, row in (
            ("other", other),
            ("first", partial),
            ("retry", done),
        )
    }
    archive = tmp_path / "collection.json"
    archive.write_text(json.dumps(calls))
    calls = json.loads(archive.read_text())
    unknown = timing.transfer_timeline(calls)
    assert unknown["cumulative_s"] > unknown["busy_union_s"]
    assert unknown["critical_path_s"] is None
    assert unknown["unavailable"] == "collection_dependencies_incomplete"
    deps = {"other": [], "first": [], "retry": ["first", "other"]}  # pool.map barrier
    known = timing.transfer_timeline(calls, dependencies=deps)
    assert known["critical_path_s"] == pytest.approx(
        max(calls[k]["elapsed_seconds"] for k in ("other", "first"))
        + calls["retry"]["elapsed_seconds"]
    )
    assert known["critical_path"][-1] == "retry"
    with pytest.raises(ValueError, match="overlaps"):
        timing.transfer_timeline(calls, dependencies={**deps, "other": ["first"]})


def test_transfer_delivery_is_neither_sum_union_nor_span():
    timing = load_mcp_module("mcp_transfer_timing")
    calls = {
        k: timing.collection_timing(a, b) for k, a, b in [("a", 0, 4), ("b", 2, 5), ("c", 8, 10)]
    }
    known = timing.transfer_timeline(calls, dependencies={"a": [], "b": [], "c": ["a"]})
    assert known["critical_path"] == ["a", "c"] and known["critical_path_s"] == 6
    assert known["busy_union_s"] == 7 and known["elapsed_s"] == 10 and known["cumulative_s"] == 9
    independent = timing.transfer_timeline(calls, dependencies={k: [] for k in calls})
    assert independent["critical_path_s"] == 4
    assert (
        timing.transfer_timeline({"a": calls["a"]}, dependencies={"a": []})["critical_path_s"]
        is None
    )
    assert timing.transfer_timeline(calls, dependencies={})["critical_path_s"] is None
    assert timing.transfer_timeline({"old": {"elapsed_seconds": 3}})["critical_path_s"] is None
    with pytest.raises(ValueError, match="repeated_collection"):
        timing.transfer_timeline(dict(calls, duplicate=calls["a"]))
