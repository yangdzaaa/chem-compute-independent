import importlib

import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)


@pytest.fixture
def poll(application):
    app, _, root, evidence = application
    readers = {}
    for engine in ("gaussian", "orca"):
        m = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
        readers[engine] = (m.VERSION, m.read_scientific)

    def run(engine="gaussian", **opts):
        service = ProjectAnalysisService(
            ProjectFileStore(root, evidence, durable_store=app.durable_store), readers=readers
        )
        spec = dict(path="run.log", engine=engine, level="SCF" if engine == "gaussian" else "FINAL")
        req = dict(operation="output_summaries", parameters=dict(sources=[spec], **opts))
        return service.execute(req)["result"]["rows"][0]

    return root / "run.log", run, evidence


def test_poll_40913(poll):
    path, run, _ = poll
    path.write_text(
        "SCF Done: E(RHF) = -1.0\n Frequencies -- -20 50 60\n Summary of Optimized Potential Surface Scan\n 1 2 3 4 5\n Eigenvalues -- -1 -2 -3 -4 -5\n 6 7 8 9 10\n Eigenvalues -- -6 -7 -8 -9 -10\n 11 12 13\n Eigenval"
    )
    a = run()
    assert a["progress"]["scan_energy_count"] == 10
    assert run()["io"]["read_bytes"] == 0
    with path.open("a") as f:
        f.write("ues -- -11 -12 -13\n Normal termination of Gaussian\n")
    b = run()
    assert b["progress"]["scan_energy_count"] == 13
    assert b["io"]["mode"] == "append" and b["io"]["parsed_bytes"] < 100
    assert b["progress"]["frequency_count"] == 3
    assert b["energy_hartree"] == -1
    assert b["progress"] == run(refresh=True)["progress"]


@pytest.mark.parametrize(
    "engine,head,step,end,restart",
    [
        (
            "gaussian",
            "Entering Gaussian System\n",
            "SCF Done: E(RHF) = -1.0\n",
            "Normal termination of Gaussian\n",
            "--Link1--\n",
        ),
        (
            "orca",
            "Program Version 6.1\n",
            "FINAL SINGLE POINT ENERGY -1.0\n",
            "****ORCA TERMINATED NORMALLY****\n",
            "JOB NUMBER 2\n",
        ),
    ],
)
def test_verified_replay(poll, engine, head, step, end, restart):
    path, run, evidence = poll
    path.write_text(head + "x" * 262141 + "\n" + step)

    def check(mode):
        actual = run(engine)
        assert actual["io"]["mode"] == mode
        cold = run(engine, refresh=True)
        for field in ("delta", "io", "parser_reused"):
            actual.pop(field)
            cold.pop(field)
        assert actual == cold
        return actual

    check("cold")
    for part in [end, restart[:3], restart[3:] + step, "Error termination\n", head + step + end]:
        with path.open("a") as f:
            f.write(part)
        row = check("append")
        assert ("energy_hartree" in row) == part.endswith(end)
    with path.open("r+b") as f:
        f.seek(132111)
        f.write(b"y")
    check("prefix_changed")
    path.write_text(head + step + end)
    check("truncated")
    other = path.with_suffix(".tmp")
    other.write_text(head + step.replace("-1", "-2") + end)
    other.replace(path)
    assert check("replacement")["energy_hartree"] == -2
    for item in (evidence / "molecular-summaries").rglob("*.json"):
        item.write_text('{"bad":1}')
    check("damaged_cache")
