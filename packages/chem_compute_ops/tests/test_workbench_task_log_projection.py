"""HTTP project lists may omit repeated file tails without changing task evidence."""

from copy import deepcopy

import pytest
from chem_compute_ops.workbench_api import create_workbench_app
from starlette.testclient import TestClient

pytest_plugins = ["packages.chem_compute_ops.tests.test_workbench_application_http"]


@pytest.mark.parametrize("suffix", ["", "/"])
def test_explicit_compact_logs_only_remove_exact_copies_from_list(setup, suffix, monkeypatch):
    service, project, application = setup
    text = "输出\n" + "X" * 6000
    logs = {"source": "remote_file_tail", "text": f"[stdout]\n{text}\n\n[stderr]\n读取失败",
            "files": [{"name": "stdout", "status": "observed", "text": text, "truncated": True},
                      {"name": "stderr", "status": "unavailable", "text": "old stderr"},
                      {"name": "extra", "status": "observed", "text": "unmerged tail"}]}
    tasks = [dict(task_id=f"t-{i}", status="running", logs=logs) for i in range(50)]

    def read(action, arguments):
        assert action == "tasks"
        if arguments.get("task_id"):
            return dict(status="ok", task=tasks[0])
        return dict(status="ok", tasks=tasks)

    monkeypatch.setattr(application, "call", read)
    base = f"/api/projects/{project.id}/tasks"
    url = base + suffix
    query = url + "?compact_logs=1"
    with TestClient(create_workbench_app(service), base_url="http://127.0.0.1") as client:
        original = client.get(url)
        compact = client.get(query)
        assert original.status_code == compact.status_code == 200
        expected = original.json()
        assert len(expected["tasks"]) == 50
        for task in expected["tasks"]:
            assert task["logs"]["files"][0].pop("text") == text
        assert compact.json() == expected
        assert len(original.content) - len(compact.content) >= 300000
        assert client.get(url + "?compact_logs=0").json() == original.json()
        assert client.get(base + "/t-0?compact_logs=1").json()["task"]["logs"] == logs
        assert client.get(url).json() == original.json()
        if "etag" in original.headers:
            full_tag, tiny_tag = original.headers["etag"], compact.headers["etag"]
            assert full_tag != tiny_tag
            for path, same, other in [(url, full_tag, tiny_tag), (query, tiny_tag, full_tag)]:
                assert client.get(path, headers={"If-None-Match": same}).status_code == 304
                assert client.get(path, headers={"If-None-Match": other}).status_code == 200
            tasks[0] = deepcopy(tasks[0])
            tasks[0]["logs"]["text"] = "updated"
            changed = client.get(query, headers={"If-None-Match": tiny_tag})
            assert changed.status_code == 200
            assert changed.json()["tasks"][0]["logs"]["files"][0]["text"] == text
