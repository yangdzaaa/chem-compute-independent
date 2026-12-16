import importlib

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
FINAL SINGLE POINT ENERGY -1.076
****ORCA TERMINATED NORMALLY****
"""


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

    r = rows()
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
