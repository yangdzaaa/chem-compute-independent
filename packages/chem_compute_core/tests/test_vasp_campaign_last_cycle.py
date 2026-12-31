"""Collected campaign summaries must not materialize full SCF histories."""

import json
from pathlib import Path

from _mcp_router_helpers import load_chem_mcp_server


def test_mixed_local_campaign_reads_closed_records_once(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
    server = load_chem_mcp_server()

    def classify():
        response = server.chem_compute_call_tool({
            "server": "vasp", "tool": "classify_vasp_campaign", "execution_mode": "assist",
            "arguments": {"backend": "local", "project_root": str(tmp_path)},
        })
        assert response["call_status"] == "ok"
        tasks = response["result"]["tasks"]
        assert len(tasks) == 4
        assert len(json.dumps(tasks)) < 12_000
        return {task["name"]: task for task in tasks}

    def make(folder, incar, text):
        path = tmp_path / folder
        path.mkdir(parents=True)
        if incar:
            (path / "INCAR").write_text(incar)
        (path / "OSZICAR").write_text(text)
        return path

    footer = " 1 F= -1.4 E0= -1.3 d E =-.1\n"
    cycle = " RMM: 7 -1.4 -0.6E-06 -0.1E-06 1 0.1E-07\n"
    single = make("w/a", "NSW=0", footer)
    (single / "OUTCAR").write_text(
        " vasp.6.4\n Iteration 1( 1)\n aborting loop because EDIFF is reached\n"
        " POSITION TOTAL-FORCE (eV/Angst)\n----\n0 0 0 .03 .04 0\n----\n"
        " free energy TOTEN = -1.40 eV\n General timing and accounting informations for this job:\n"
    )
    md = "".join(f"{cycle} {n} T= 300. E= -0.88 F= -1.5 E0= -1.3 EK= 0.62\n" for n in range(1, 901))
    make("y/sub/b", "NSW=1200; IBRION=0", md)
    make("y/c", None, cycle + footer + footer)
    restarted = make("z/d", "NSW=100; IBRION=1", (cycle + footer) * 3)
    tail = restarted / "OSZICAR"
    pending = " CG : 1 -1.5 -0.1E-02 -0.2E-02 1 0.1E-07\n"
    with tail.open("a") as handle:
        handle.write(pending + " 2 F= -1.")

    original = Path.read_bytes

    def no_full_history(path):
        assert path.name not in {"OSZICAR", "OUTCAR"}
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", no_full_history)
    rows = classify()
    assert [rows[k]["task_family"] for k in "abcd"] == ["static", "aimd", "generic", "relax"]
    assert rows["a"]["state"] == "finished"
    assert rows["a"]["metrics"]["max_force_ev_per_ang"] == 0.05
    assert rows["a"]["metrics"]["energy_toten_ev"] == -1.4
    assert rows["a"]["metrics"]["oszicar_last_electronic_iteration"] is None
    assert all(rows[k]["state"] != "finished" for k in "bcd")
    assert rows["b"]["metrics"]["ionic_steps"] == 900
    assert rows["b"]["metrics"]["oszicar_last_free_energy_ev"] == -1.5
    assert rows["b"]["metrics"]["oszicar_last_electronic_iteration"] == 7
    assert rows["c"]["metrics"]["oszicar_last_electronic_iteration"] is None
    step = rows["d"]["metrics"]
    assert step["ionic_steps"] == 3 and step["oszicar_segments"] == 3
    assert step["oszicar_last_step"] == 1 and step["oszicar_last_free_energy_ev"] == -1.4
    assert step["oszicar_last_electronic_iteration"] == 7
    assert step["oszicar_pending_electronic_rows"] == 1
    assert step["oszicar_status"] == "trailing_record_incomplete"

    with tail.open("a") as handle:
        handle.write("53 E0= -1.52 d E = -.13\n")
    step = classify()["d"]["metrics"]
    assert step["ionic_steps"] == 4 and step["oszicar_last_step"] == 2
    assert step["oszicar_last_free_energy_ev"] == -1.53
    assert step["oszicar_last_electronic_iteration"] == 1
    assert step["oszicar_pending_electronic_rows"] == 0
    assert "oszicar_status" not in step

    tail.write_text("X" * 70_000)
    assert classify()["d"]["metrics"]["oszicar_status"] == "unreadable_or_invalid"
