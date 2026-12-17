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
        spec.update(opts.pop("source", {}))
        if "segment_index" in opts:
            spec["segment_index"] = opts.pop("segment_index")
        req = dict(operation="output_summaries", parameters=dict(sources=[spec], **opts))
        return service.execute(req)["result"]["rows"][0]

    return root / "run.log", run, evidence


def test_poll_40913(poll):
    path, run, _ = poll
    steps = "".join(f"On scan point {i} out of 13\nOptimization completed.\n" for i in range(1, 14))
    path.write_text(
        "SCF Done: E(RHF) = -1.0\n Frequencies -- -20 50 60\n" + steps
        + " Summary of Optimized Potential Surface Scan\n 1 2 3 4 5\n Eigenvalues -- -1 -2 -3 -4 -5\n"
        + " 6 7 8 9 10\n Eigenvalues -- -6 -7 -8 -9 -10\n 11 12 13\n Eigenval"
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
    "engine,base,late",
    [
        ("gaussian", "SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n", " Frequencies -- 100\n"),
        ("gaussian", "SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n", " BSSE energy = 0.003\n"),
        ("orca", "FINAL SINGLE POINT ENERGY -1\n****ORCA TERMINATED NORMALLY****\n", "VIBRATIONAL FREQUENCIES\n"),
        ("orca", "FINAL SINGLE POINT ENERGY -1\n****ORCA TERMINATED NORMALLY****\n", " E(CCSD(T)) ... -2\n"),
    ],
)
def test_append_unscoped_results_revokes_accepted_energy(poll, engine, base, late):
    path, run, _ = poll
    path.write_text(base)
    assert run(engine)["energy_hartree"] == -1
    with path.open("a") as stream:
        stream.write(late)
    appended = run(engine)
    cold = run(engine, refresh=True)
    assert appended["io"]["mode"] == "append"
    assert appended["io"]["parsed_bytes"] == len(late)
    assert appended["status"] == cold["status"] == "blocked"
    assert appended["reason"] == cold["reason"] == "ambiguous_restart_after_termination"
    assert "energy_hartree" not in appended
    path.write_text(base)
    assert run(engine)["energy_hartree"] == -1


def test_writer_during_verified_read(poll, monkeypatch):
    import hashlib

    from chem_compute_ops.molecular_polling import Parts

    path, run, _ = poll
    data = b"SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian\n"
    path.write_bytes(data)
    spec = dict(parts=[dict(path=path.name, sha256=hashlib.sha256(data).hexdigest())])
    original = Parts.read

    def interleaved(self, n):
        chunk = original(self, n)
        if self.validate:
            with path.open("ab") as writer:
                writer.write(b"--Link1--\n")
        return chunk

    with monkeypatch.context() as patch:
        patch.setattr(Parts, "read", interleaved)
        row = run(source=spec)
        assert row["reason"] == "source_changed_during_analysis_read"
        assert "energy_hartree" not in row
    assert run(source=spec)["reason"] == "part_digest_mismatch"
    path.write_bytes(data)
    assert run(source=spec)["energy_hartree"] == -1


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


def test_sealed_chunks(poll):
    import hashlib

    path, run, _ = poll
    path.write_bytes(b"abc\n" * 250000 + b"SCF Done: E(RHF) = -")

    def part(f):
        return {"path": f.name, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}

    parts = [part(path)]

    def read(**kw):
        return run(source=dict(parts=parts), **kw)

    assert read()["io"]["read_bytes"] == path.stat().st_size
    tail = path.with_name("tail")
    tail.write_bytes(b"2.0\n")
    parts.append(part(tail))
    r = read()
    assert r["io"]["read_bytes"] == 4
    assert r["progress"] == read(refresh=True)["progress"]
    with path.open("r+b") as f:
        f.write(b"d")
    assert read()["reason"] == "part_digest_mismatch"


def test_sealed_restart_finishes_split_line_without_rereading_old_part(poll):
    import hashlib

    path, run, _ = poll
    first = b"SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n--Link1--\nSCF Done: E(RHF) = -"
    second = b"2\nNormal termination of Gaussian\n"
    tail = path.with_name("tail")
    path.write_bytes(first)
    tail.write_bytes(second)
    parts = [{"path": path.name, "sha256": hashlib.sha256(first).hexdigest()}]
    pending = run(source=dict(parts=parts))
    assert pending["reason"] == "partial_line_pending"
    parts.append({"path": tail.name, "sha256": hashlib.sha256(second).hexdigest()})
    result = run(source=dict(parts=parts, read_budget_bytes=len(second)))
    assert result["energy_hartree"] == -2
    assert result["io"]["read_bytes"] == len(second)
    assert result["reviewed_segment"] == run(source=dict(parts=parts), refresh=True)["reviewed_segment"]


def test_sealed_review_reused(poll):
    path, run, _ = poll
    original = "SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian\n"
    path.write_text(original + "--Link1--\nSCF Done: E(RHF) = -2.0\n")
    first = run(segment_index=0)
    assert first["io"]["final_review_bytes"] == 0
    assert first["io"]["buffered_review_bytes"] == len(original)
    with path.open("a") as f:
        f.write("SCF Done: E(RHF) = -3.0\n")
    row = run(segment_index=0)
    assert row["energy_hartree"] == -1 and row["io"]["review_reused"]
    assert row["progress"]["segment"] == 1 and row["segment"] == 0
    assert run()["status"] == "blocked"


def test_completed_restart_reuses_verified_new_bytes(poll):
    import hashlib

    logfile, run, _ = poll
    initial = b"SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian\n"
    logfile.write_bytes(initial)
    parts = [dict(path=logfile.name, sha256=hashlib.sha256(initial).hexdigest())]
    assert run(source=dict(parts=parts))["energy_hartree"] == -1
    assert not run(source=dict(parts=parts), segment_index=0)["reviewed_segment"]["historical"]
    new = b"--Link1--\nSCF Done: E(RHF) = -2.0\nNormal termination of Gaussian\n"
    tail = logfile.with_name("restart.part")
    tail.write_bytes(new)
    parts.append(dict(path=tail.name, sha256=hashlib.sha256(new).hexdigest()))
    appended = run(source=dict(parts=parts))
    assert appended["energy_hartree"] == -2 and appended["segment"] == 1
    assert appended["reviewed_segment"] == {
        "start_byte": len(initial),
        "end_byte_exclusive": len(initial) + len(new),
        "sha256": hashlib.sha256(new).hexdigest(),
        "historical": False,
    }
    assert appended["io"]["read_bytes"] == len(new)
    assert appended["io"]["final_review_bytes"] == 0
    assert appended["io"]["buffered_review_bytes"] == len(new)
    cold = run(source=dict(parts=parts), refresh=True)
    assert cold["progress"] == appended["progress"]
    assert cold["reviewed_segment"] == appended["reviewed_segment"]
    historic = run(source=dict(parts=parts), segment_index=0)
    assert historic["reviewed_segment"]["historical"]
    assert historic["io"]["review_reused"]
    assert historic["reviewed_segment"]["sha256"] == hashlib.sha256(initial).hexdigest()
    tail.write_bytes(new[:-2])
    assert run(source=dict(parts=parts))["reason"] == "part_digest_mismatch"
    tail.write_bytes(new)
    recovered = run(source=dict(parts=parts))
    assert recovered["reviewed_segment"] == cold["reviewed_segment"]
    assert recovered["io"]["mode"] == "parts_resume"
    assert recovered["io"]["read_bytes"] == len(new)


def test_same_size_early_rewrite_cold_parity_without_a_second_prefix_read(poll):
    path, run, _ = poll
    old = b"SCF Done: E(RHF) = -1.0\n" + b"test line\n" * 50000
    path.write_bytes(old)
    assert run()["progress"]["energy_trend_hartree"] == [-1.0]
    same_size = old.replace(b"-1.0", b"-2.0", 1)
    path.write_bytes(same_size)
    current = run()
    assert current["io"]["mode"] == "prefix_changed"
    assert current["io"]["read_bytes"] == len(old)
    assert current["io"]["changed_window"] == {"start_byte": 0, "end_byte_exclusive": len(old)}
    assert current["progress"] == run(refresh=True)["progress"]
    assert current["progress"]["energy_trend_hartree"] == [-2.0]


def test_growth_with_early_rewrite_stops_at_first_divergent_block(poll, monkeypatch):
    from chem_compute_ops import molecular_polling

    block_size = 1024
    monkeypatch.setattr(molecular_polling, "REVISION_BLOCK_BYTES", block_size)
    path, run, _ = poll
    path.write_bytes(b"SCF Done: E(RHF) = -2.0\n" + b" comment\n" * 800)
    assert run()["progress"]["energy_trend_hartree"] == [-2.0]
    with path.open("r+b") as output:
        output.seek(len(b"SCF Done: E(RHF) = -"))
        output.write(b"9")
        output.seek(0, 2)
        output.write(b"Normal termination of Gaussian\n")
    replay = run(source={"read_budget_bytes": path.stat().st_size + block_size})
    assert replay["io"]["mode"] == "prefix_changed"
    assert replay["io"]["read_bytes"] == path.stat().st_size + block_size
    assert replay["io"]["changed_window"] == {"start_byte": 0, "end_byte_exclusive": block_size}
    assert replay["energy_hartree"] == -9.0
    cold = run(refresh=True)
    for field in ("sha256", "reviewed_segment", "progress"):
        assert replay[field] == cold[field]


def test_gzip_requires_a_plain_text_source_for_polling(poll):
    from gzip import compress

    path, run, _ = poll
    text = b"SCF Done: E(RHF) = -1.0\nNormal termination of Gaussian\n"
    path.write_bytes(compress(text))
    blocked = run()
    assert blocked["status"] == "blocked"
    assert blocked["reason"] == "compressed_log_requires_plain_text"
    path.write_bytes(text)
    assert run()["energy_hartree"] == -1


def test_revision_window_bounds_a_mid_file_edit(poll, monkeypatch):
    from chem_compute_ops import molecular_polling

    monkeypatch.setattr(molecular_polling, "REVISION_BLOCK_BYTES", 16)
    path, run, _ = poll
    text = b"#p HF/STO-3G\n\n" + b"comment\n" * 20 + b"SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n"
    path.write_bytes(text)
    before = run()
    modified = 89
    with path.open("r+b") as stream:
        stream.seek(modified)
        stream.write(b"x")
    after = run()
    assert after["io"]["changed_window"] == {"start_byte": 80, "end_byte_exclusive": 96}
    assert after["reviewed_segment"]["sha256"] != before["reviewed_segment"]["sha256"]
    assert after["energy_hartree"] == before["energy_hartree"] == -1
    with path.open("ab") as stream:
        stream.write(b"\n")
    assert "changed_window" not in run()["io"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_long_complete_segment_fits_review_budget(poll, engine):
    path, run, _ = poll
    energy, end = {
        "gaussian": (b"SCF Done: E(RHF) = -1.25\n", b"Normal termination of Gaussian\n"),
        "orca": (b"FINAL SINGLE POINT ENERGY -1.25\n", b"****ORCA TERMINATED NORMALLY****\n"),
    }[engine]
    initial = b" log filler\n" * 365000 + energy
    path.write_bytes(initial)
    size = len(initial) + len(end)
    source = dict(read_budget_bytes=size, include_evidence=True)
    assert run(engine, source=source)["reason"] == "normal_termination_pending"
    with path.open("ab") as stream:
        stream.write(end)
    appended = run(engine, source=source)
    assert appended["io"]["mode"] == "append"
    assert appended["io"]["progress_chunks"] == 1
    assert appended["io"]["review_passes"] == 1
    assert appended["io"]["read_bytes"] == size
    assert appended["io"]["final_review_bytes"] == 0
    cold = run(engine, source=source, refresh=True)
    assert cold["io"]["read_bytes"] == size
    assert cold["io"]["review_scanned_bytes"] == size
    assert cold["status"] == "available" and cold["energy_hartree"] == -1.25
    for field in ("progress", "reviewed_segment", "evidence", "sha256"):
        assert appended[field] == cold[field]


def test_cold_read_keeps_recent_review_bytes_for_a_short_restart(poll, monkeypatch):
    import hashlib

    monkeypatch.setattr("chem_compute_ops.molecular_polling.REVIEW_BUFFER_LIMIT", 512)
    path, run, _ = poll
    prefix = b"SCF Done: E(RHF) = -1.0\n" + b" line\n" * 50000
    prefix += b"Normal termination of Gaussian\n"
    restart = b"--Link1--\nSCF Done: E(RHF) = -2.0\nNormal termination of Gaussian\n"
    path.write_bytes(prefix + restart)
    result = run(refresh=True)
    assert result["io"]["read_bytes"] == len(prefix + restart)
    assert result["io"]["buffered_review_bytes"] == len(restart)
    assert result["reviewed_segment"]["sha256"] == hashlib.sha256(restart).hexdigest()
    historic = run(segment_index=0, refresh=True)
    assert historic["io"]["final_review_bytes"] == 0
    assert historic["io"]["inline_review_bytes"] == len(prefix)
    assert "spooled_source_bytes" not in historic["io"]
    assert historic["energy_hartree"] == -1


def test_large_file_reviews_medium_latest_job_from_the_first_source_read(poll, monkeypatch):
    from chem_compute_ops import molecular_polling

    monkeypatch.setattr(molecular_polling, "REVIEW_BUFFER_LIMIT", 30000)
    path, run, _ = poll
    prefix = b" filler\n" * 8000 + b"SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n"
    restart = b"--Link1--\n" + b" filler\n" * 3000 + b"SCF Done: E(RHF) = -2\nNormal termination of Gaussian\n"
    path.write_bytes(prefix + restart)
    row = run(source={"read_budget_bytes": len(prefix + restart)})
    assert row["energy_hartree"] == -2
    assert row["io"]["read_bytes"] == len(prefix + restart)
    assert row["io"]["final_review_bytes"] == 0
    assert "buffered_review_bytes" not in row["io"]


@pytest.mark.parametrize("engine,step,termination", [
    ("gaussian", b"SCF Done: E(RHF) = -3\n", b"Normal termination of Gaussian\n"),
    ("orca", b"FINAL SINGLE POINT ENERGY -3\n", b"****ORCA TERMINATED NORMALLY****\n"),
])
def test_pending_large_append_verifies_prefix_without_scientific_replay(
    poll, monkeypatch, engine, step, termination
):
    monkeypatch.setattr("chem_compute_ops.molecular_polling.REVIEW_BUFFER_LIMIT", 5000)
    path, run, _ = poll
    initial = b" filler\n" * 1000
    path.write_bytes(initial)
    assert run(engine)["status"] == "blocked"
    with path.open("ab") as stream:
        stream.write(step)
    row = run(engine, source={"read_budget_bytes": len(initial) + len(step)})
    assert row["io"]["mode"] == "append"
    assert row["io"]["read_bytes"] == len(initial) + len(step)
    assert row["io"]["parsed_bytes"] == len(step)
    assert row["io"].get("inline_review_bytes", 0) == 0
    assert row["status"] == "blocked"
    with path.open("ab") as stream:
        stream.write(termination)
    finished = run(engine, source={"read_budget_bytes": path.stat().st_size})
    cold = run(engine, refresh=True)
    assert finished["energy_hartree"] == -3
    assert finished["reviewed_segment"] == cold["reviewed_segment"]


@pytest.mark.parametrize("engine", ["gaussian", "orca"])
def test_streamed_review_matches_full_segment_with_geometry_and_thermal_records(poll, engine, monkeypatch):
    from packages.chem_compute_ops.tests.test_molecular_irc import witness

    from chem_compute_ops import molecular_polling

    path, run, _ = poll
    if engine == "gaussian":
        original = witness(engine, "reactant")
        original = original.replace("SCF Done:", "SCF Done: E(UHF) = -115\n Frequencies -- 4200\nSCF Done:")
        original = original.replace("Normal termination", " AtmWgt= 12.0 16.0 1.0\nNormal termination")
    else:
        original = witness(engine, "reactant").replace("THE OPTIMIZATION HAS CONVERGED\n", "")
        original = original.replace(
            "****ORCA", "Temperature ... 298.15 K\nPressure ... 1 atm\n"
            "Total Enthalpy ... -112.4 Eh\nFinal Gibbs free energy ... -112.43 Eh\n****ORCA",
        )
    path.write_text((" comment padding\n" * 16000) + original)
    evidence = dict(include_evidence=True)
    ordinary = run(engine, source=evidence, refresh=True)
    assert ordinary["status"] == "available"
    monkeypatch.setattr(molecular_polling, "REVIEW_BUFFER_LIMIT", 512)
    streamed = run(engine, source={**evidence, "read_budget_bytes": path.stat().st_size}, refresh=True)
    assert streamed["io"]["read_bytes"] == path.stat().st_size
    assert streamed["io"]["final_review_bytes"] == 0
    for key in ordinary.keys() - {"io"}:
        assert ordinary[key] == streamed[key], key


def test_changed_prefix_discards_inline_evidence_across_split_restart(poll, monkeypatch):
    from chem_compute_ops import molecular_polling

    monkeypatch.setattr(molecular_polling, "REVIEW_BUFFER_LIMIT", 512)
    path, run, _ = poll
    first = b"SCF Done: E(RHF) = -1\nNormal termination of Gaussian\n"
    prefix = first + b" filler\n" * 32766
    prefix += b" " * (262141 - len(prefix)) + b"\n"
    second = b"--Link1--\n SCF Done: E(RHF) = -2\n"
    path.write_bytes(prefix + second + b" filler\n" * 300)
    assert run()["status"] == "blocked"
    with path.open("r+b") as stream:
        stream.seek(len(prefix) + second.index(b"-2") + 1)
        stream.write(b"3")
        stream.seek(0, 2)
        stream.write(b"Normal termination of Gaussian\n")
    current = run()
    cold = run(refresh=True)
    assert current["io"]["mode"] == "prefix_changed"
    assert current["energy_hartree"] == -3
    assert cold["io"]["final_review_bytes"] == 0
    for key in ("energy_hartree", "progress", "reviewed_segment", "sha256"):
        assert current[key] == cold[key]
    assert run(segment_index=0, refresh=True)["energy_hartree"] == -1


def test_orca_restart_banner_without_second_version(poll):
    path, run, _ = poll
    path.write_text(
        "Program Version 6.1\nFINAL SINGLE POINT ENERGY -2.0\n****ORCA TERMINATED NORMALLY****\n"
    )
    assert run("orca")["status"] == "available"
    with path.open("a") as f:
        f.write("INPUT FILE\n| 1> ! HF STO-3G\n")
    assert run("orca")["status"] == "blocked"
    with path.open("a") as f:
        f.write("FINAL SINGLE POINT ENERGY -1.0\n****ORCA TERMINATED NORMALLY****\n")
    assert run("orca")["energy_hartree"] == -1
    assert run("orca", segment_index=0)["energy_hartree"] == -2


def test_orca_rejects_unmarked_restart_after_normal_termination(poll):
    path, run, _ = poll
    path.write_text("FINAL SINGLE POINT ENERGY -2.0\n****ORCA TERMINATED NORMALLY****\n")
    assert run("orca")["energy_hartree"] == -2
    with path.open("a") as stream:
        stream.write("FINAL SINGLE POINT ENERGY -3.0\n")
    row = run("orca")
    assert row["reason"] == "ambiguous_restart_after_termination"
    assert "energy_hartree" not in row


def test_orca_scan_exposes_confirmed_points_and_resets_after_restart(poll):
    path, run, _ = poll
    first = """Program Version 6.1.1
RELAXED SURFACE SCAN STEP 1
FINAL SINGLE POINT ENERGY -2.0
THE OPTIMIZATION HAS CONVERGED
RELAXED SURFACE SCAN STEP 2
FINAL SINGLE POINT ENERGY -1.9
"""
    path.write_text(first)
    initial = run("orca")
    assert initial["progress"]["scan_energy_count"] == 1
    assert initial["progress"]["last_confirmed_scan_point"] == {"point": 1, "energy_hartree": -2}
    with path.open("a") as stream:
        stream.write("THE OPTIMIZATION DID NOT CONVERGE\n****ORCA TERMINATED NORMALLY****\n")
    failed = run("orca")
    assert failed["reason"] == "optimization_or_scan_failed"
    assert failed["progress"] == run("orca", refresh=True)["progress"]
    assert failed["progress"]["scan_energy_count"] == 1
    with path.open("a") as stream:
        stream.write("JOB NUMBER 2\nFINAL SINGLE POINT ENERGY -3\n****ORCA TERMINATED NORMALLY****\n")
    final = run("orca")
    assert final["energy_hartree"] == -3
    assert "scan_point" not in final["progress"]
    assert run("orca", segment_index=0)["reason"] == "orca_relaxed_scan_requires_point_qualification"


def test_orca_opt_final_and_ambiguous_sequence(poll):
    path, run, _ = poll
    text = """Program Version 6.1
 With contributions from (in alphabetic order):
 Developer : QM/MM, Optimizer
 INPUT FILE
FINAL SINGLE POINT ENERGY -1.0
*** THE OPTIMIZATION HAS CONVERGED ***
*** FINAL ENERGY EVALUATION AT THE STATIONARY POINT ***
FINAL SINGLE POINT ENERGY -1.2
*** OPTIMIZATION RUN DONE ***
VIBRATIONAL FREQUENCIES
  1: -12.0 cm**-1
NORMAL MODES
  1: 90.0 cm**-1
****ORCA TERMINATED NORMALLY****
"""
    path.write_text(text)
    row = run("orca")
    assert row["energy_hartree"] == -1.2
    assert row["progress"]["frequency_count"] == 1
    for modified in (
        text.replace("HAS CONVERGED", "FAILED"),
        text.replace("RUN DONE", "RUN STOPPED"),
        "QM/MM\n" + text,
    ):
        path.write_text(modified)
        assert run("orca")["status"] == "blocked"


def test_running_step_delta_and_restart(poll):
    path, run, _ = poll
    path.write_text("""SCF Done: E(RHF) = -1
 Item Value Threshold Converged?
 Maximum Force 0.02 0.01 NO
 RMS Force 0.01 0.01 YES
 Maximum Displacement 0.02 0.01 NO
 RMS Displacement 0.01 0.01 YES
 Point Number 3 in FORWARD path direction
 CCSD(T)= -1.09
""")
    p = run()["progress"]
    assert p["irc_forward_point"] == 3 and p["correlated_total_hartree"]["CCSD(T)"] == -1.09
    with path.open("a") as f:
        f.write(
            "SCF Done: E(RHF) = -1.5\n Item Value Threshold Converged?\n Maximum Force 0.01 0.01 YES\n"
        )
    r = run()
    assert r["delta"]["energy_hartree"] == -0.5
    assert r["progress"]["max_force_ratio_trend"] == [2]
    assert not r["progress"]["correlated_total_hartree"]
    with path.open("a") as f:
        f.write("Normal termination of Gaussian\nSCF Done: E(RHF) = -2\n")
    assert run()["status"] == "blocked"


@pytest.mark.parametrize(("engine", "prefix", "point", "continuation", "termination", "key"), [
    ("gaussian", "SCF Done: E(RHF) = -2\n", "Point Number: 100\n", "Path Number: 2\n",
     "Normal termination of Gaussian\n", "irc_reverse_point"),
    ("orca", "FINAL SINGLE POINT ENERGY -2\n", "IRC POINT #10", "0\n",
     "****ORCA TERMINATED NORMALLY****\n", "irc_point"),
])
def test_irc_progress_across_reads_and_ambiguous_restart(
    poll, engine, prefix, point, continuation, termination, key,
):
    path, run, _ = poll
    path.write_text(prefix + point)
    assert key not in run(engine)["progress"]
    with path.open("a") as output:
        output.write(continuation + termination)
    latest = run(engine)
    assert latest["progress"][key] == 100
    assert latest["progress"] == run(engine, refresh=True)["progress"]
    with path.open("a") as output:
        output.write(point + continuation)
    stale = run(engine)
    assert stale["status"] == "blocked"
    assert stale["reason"] == "ambiguous_restart_after_termination"
    path.write_text(prefix + termination)
    assert run(engine)["energy_hartree"] == -2
