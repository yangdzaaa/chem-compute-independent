import importlib

import pytest
from chem_compute_ops.project_analysis import ProjectAnalysisService
from chem_compute_ops.project_file_store import ProjectFileStore

pytest_plugins = ("packages.chem_compute_ops.tests.test_project_application",)

LOG = """SCF Done: E(RHF) = -1.0
 EUMP2 = -1.05D+00
 CCSD(T)= -1.075D+00
 Summary of Natural Population Analysis:
 H 1 0.050 0 0 0 0
 H 2 -0.050 0 0 0 0
 * Total *
 Wiberg bond index matrix in the NAO basis:
 Atom 1 2
 1. H 0.00 0.98
 2. H 0.98 0.00
 Wiberg bond index, Totals by atom:
 Normal termination of Gaussian
"""
OUT = """Program Version 6.1.0
 | 1> ! DLPNO-CCSD(T) def2-TZVP
 --- The Coupled-Cluster iterations have converged ---
 E(CCSD(T)) ... -1.076
FINAL SINGLE POINT ENERGY -1.076
****ORCA TERMINATED NORMALLY****
"""


def test_orca_correlated_totals_require_same_segment_method_and_numeric_evidence(application):
    from chem_compute_orca.scientific_reader import VERSION, read_scientific

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"orca": (VERSION, read_scientific)},
    )
    path = root / "correlated.out"
    spec = dict(engine="orca", level="DLPNO-CCSD(T)", path=path.name)
    args = dict(operation="output_summaries", parameters={"sources": [spec]})

    def read():
        return service.execute(args)["result"]["rows"][0]

    path.write_text(OUT.replace(" E(CCSD(T)) ... -1.076\n", " E(CCSD) ... -1.076\n"))
    assert read()["reason"] == "orca_correlated_energy_evidence_missing"
    path.write_text(OUT.replace("E(CCSD(T)) ... -1.076", "E(CCSD(T)) ... -1.075"))
    assert read()["reason"] == "orca_correlated_energy_mismatch"
    path.write_text(OUT)
    fixed = read()
    assert fixed["energy_hartree"] == -1.076
    assert fixed["printed_electronic"]["energy_evidence"]["label"] == "E(CCSD(T))"


@pytest.mark.parametrize("streaming", [False, True])
def test_orca_correlated_method_checks_agree_between_full_and_stream(streaming):
    from chem_compute_orca.scientific_reader import read_scientific

    level = "DLPNO-CCSD(T)"
    commented = OUT.replace("! DLPNO-CCSD(T) def2-TZVP", "! HF def2-TZVP # DLPNO-CCSD(T)")
    mixed = OUT.replace(" --- The", " | 2> %casscf nel 2 norb 2 end\n --- The")
    valid = OUT.replace("! DLPNO-CCSD(T) def2-TZVP", "! DLPNO-CCSD(T) def2-TZVP # CASSCF")
    def summarize(text):
        raw = text.encode()
        options = {"review_blocks": raw.splitlines(keepends=True)} if streaming else {}
        return read_scientific("correlated.out", raw, summary_level=level, **options)

    for invalid in (commented, mixed):
        with pytest.raises(ValueError, match="orca_method_not_confirmed"):
            summarize(invalid)
    assert summarize(valid)["energy_hartree"] == -1.076


def test_gaussian_correlated_totals_ignore_archive_comments_and_reject_late_results(application):
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"gaussian": (VERSION, read_scientific)},
    )
    path = root / "correlated.log"
    spec = dict(engine="gaussian", level="MP2", path=path.name)
    args = dict(operation="output_summaries", parameters={"sources": [spec]})
    initial = "SCF Done: E(RHF) = -1\n Archive EUMP2= -80.0\n Normal termination of Gaussian\n"
    path.write_text(initial)
    assert service.execute(args)["result"]["rows"][0]["reason"] == "requested_gaussian_total_unavailable"
    with path.open("a") as out:
        out.write(" E2 = -0.02 EUMP2 = -1.02\n")
    assert service.execute(args)["result"]["rows"][0]["reason"] == "ambiguous_restart_after_termination"
    path.write_text(initial.replace(" Archive EUMP2= -80.0", " E2 = -0.02 EUMP2 = -1.02"))
    assert service.execute(args)["result"]["rows"][0]["energy_hartree"] == -1.02


def test_gaussian_composite_and_mp4_totals_are_route_bound(application):
    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"gaussian": (VERSION, read_scientific)},
    )
    path = root / "composite.log"
    path.write_text(
        "#p G4 SP\n-----\n"
        " SCF Done: E(RHF) = -40.0 A.U.\n"
        " G4(0 K) = -40.123456\n"
        " Normal termination of Gaussian 16\n"
    )
    request = {"operation": "output_summaries", "parameters": {"sources": [
        {"engine": "gaussian", "level": "G4", "path": path.name},
    ]}}
    row = service.execute(request)["result"]["rows"][0]
    assert row["energy_hartree"] == -40.123456
    assert row["printed_electronic"]["composite_totals"]["G4"]["label"] == "G4(0 K)"

    path.write_text(
        "#p MP4/cc-pVTZ SP\n-----\n"
        " SCF Done: E(RHF) = -40.0 A.U.\n"
        " E4(DQ)= -0.0100D+00 UMP4(DQ)= -40.123456D+00\n"
        " E4(SDTQ)= -0.0200D+00 UMP4(SDTQ)= -40.234567D+00\n"
        " Normal termination of Gaussian 16\n"
    )
    request["parameters"]["sources"][0].update(level="MP4")
    row = service.execute(request)["result"]["rows"][0]
    assert row["energy_hartree"] == -40.234567
    path.write_text(path.read_text().replace("MP4/cc-pVTZ", "MP2/cc-pVTZ"))
    assert service.execute(request)["result"]["rows"][0]["reason"] == "gaussian_method_not_confirmed"


def test_batch_cache_failure_and_replacement(application):
    app, _, root, evidence = application
    readers = {}
    for engine in ("gaussian", "orca"):
        m = importlib.import_module("chem_compute_" + engine + ".scientific_reader")
        readers[engine] = (m.VERSION, m.read_scientific)
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store), readers=readers
    )
    path = root / "a.log"
    path.write_text(LOG)
    (root / "b.out").write_text(OUT)
    a = dict(engine="gaussian", level="CCSD(T)", path="a.log")
    b = dict(engine="orca", level="DLPNO-CCSD(T)", path="b.out")
    req = dict(
        operation="output_summaries",
        parameters=dict(
            workers=2,
            sources=[a, b, a, dict(a, level="MP2"), dict(b, level="MP2"), dict(b, path="missing")],
        ),
    )

    def rows():
        return service.execute(req)["result"]["rows"]

    mixed = service.execute(req)["result"]
    r = mixed["rows"]
    assert mixed["source_counts"] == {"available": 4, "blocked": 2}
    page = dict(req["parameters"], page={"limit": 5})
    first = service.execute(dict(req, parameters=page))["result"]
    revisions = {row["row_id"]: row["row_revision"] for row in first["rows"]}
    delta = service.execute(dict(req, parameters=dict(page, previous_revisions=revisions, changed_only=True)))
    assert delta["result"]["rows"] == []
    assert delta["result"]["source_counts"] == {"available": 4, "blocked": 1}
    saved = service.execute(dict(req, output_path="summary.json"))
    assert saved["status"] == "saved" and saved["source_counts"] == mixed["source_counts"]
    assert [v["energy_hartree"] for v in r[:4]] == [-1.075, -1.076, -1.075, -1.05]
    assert r[0]["printed_electronic"]["wiberg"][0]["order"] == 0.98
    assert r[0]["printed_electronic"]["npa"][1]["charge_e"] == -0.05
    assert all(v["status"] == "blocked" for v in r[4:])
    candidate = "a" * 64
    path.write_text(candidate + "\n" + LOG)
    tagged = service.execute(
        dict(
            operation="output_summaries",
            parameters=dict(
                sources=[a, dict(a, candidate_id=candidate), dict(a, candidate_id="b" * 64)],
                workers=2,
                refresh=True,
            ),
        )
    )["result"]
    assert tagged["unique_count"] == 3 and tagged["parsed_source_count"] == 1
    assert [row["status"] for row in tagged["rows"]] == ["available", "available", "blocked"]
    assert tagged["rows"][2]["reason"] == "candidate_title_missing_or_mismatched"
    path.write_text(LOG)
    rows()
    assert rows()[0]["parser_reused"]
    path.write_text(LOG + "--Link1--\nSCF Done: E(RHF) = -1.1\n")
    assert rows()[0]["status"] == "blocked"
    path.write_text(LOG.replace("-1.075", "-1.080"))
    assert rows()[0]["energy_hartree"] == -1.08
    tag = "a" * 64
    req["parameters"]["sources"] = [dict(s, candidate_id=tag) for s in (a, b)]
    assert all(r["status"] == "blocked" for r in rows())
    path.write_text(tag + "\n" + LOG)
    (root / "b.out").write_text(OUT.replace("FINAL", f" | 2> # {tag}\nFINAL"))
    assert all(r["status"] == "available" for r in rows())
    req["parameters"]["sources"][0]["candidate_id"] = "b" * 64
    assert rows()[0]["status"] == "blocked"


def test_compact_segments_keep_identity_and_manifest_digest(application):
    import hashlib

    from chem_compute_gaussian.scientific_reader import VERSION, read_scientific

    app, _, root, evidence = application
    service = ProjectAnalysisService(
        ProjectFileStore(root, evidence, durable_store=app.durable_store),
        readers={"gaussian": (VERSION, read_scientific)},
    )
    parts = []
    for number, line in enumerate(LOG.splitlines(keepends=True)):
        path = root / ("chunk.log" if number == 0 else f"chunk-{number}.part")
        raw = line.encode()
        path.write_bytes(raw)
        parts.append({"path": path.name, "sha256": hashlib.sha256(raw).hexdigest()})
    spec = dict(engine="gaussian", level="CCSD(T)", path="chunk.log", parts=parts)
    request = {"operation": "output_summaries", "parameters": {"sources": [spec]}}
    full = service.execute(request)["result"]
    request["parameters"]["detail"] = "compact"
    compact = service.execute(request)["result"]
    assert full["analysis_id"] == compact["analysis_id"]
    row = compact["rows"][0]
    assert row["energy_hartree"] == -1.075
    assert row["manifest_sha256"] == full["rows"][0]["manifest_sha256"]
    assert row["parts_count"] == len(parts)
    assert "parts" not in row and row["io"]["read_bytes"] == 0
