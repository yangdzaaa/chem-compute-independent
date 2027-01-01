def test_import_chem_compute_cli() -> None:
    import chem_compute_cli

    assert chem_compute_cli.__version__ == "0.1.0"


def test_help_and_project_client_do_not_load_in_process_engines(tmp_path) -> None:
    """Use a clean interpreter: other CLI tests exercise the full plugin registry."""
    import json
    import subprocess
    import sys

    request = tmp_path / "request.json"
    request.write_text('{"fields":["task_id","engine"]}', encoding="utf-8")
    code = """
import json
import sys
sys.path[:] = json.loads(sys.argv[1])
from typer.testing import CliRunner
from chem_compute_cli.main import app
from chem_compute_cli import project_client

runner = CliRunner()
for args in (["--help"], ["project", "--help"], ["worker", "--help"]):
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output

def read_only(action, arguments, *, manager_root):
    assert action == "tasks" and arguments["fields"] == ["task_id", "engine"]
    return {"status": "ok", "tasks": []}

project_client.call_project_action = read_only
result = runner.invoke(app, ["project", "tasks", "--request", sys.argv[2]])
assert result.exit_code == 0 and json.loads(result.stdout)["tasks"] == [], result.output
loaded = {name for name in sys.modules if name.startswith("chem_compute_")}
assert all(name.split(".")[0] == "chem_compute_cli" for name in loaded), loaded
"""

    result = subprocess.run(
        [sys.executable, "-c", code, json.dumps(sys.path), str(request)],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stderr
