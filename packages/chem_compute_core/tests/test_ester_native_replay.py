"""Readback and restart invariants without launching an external program."""

import json
from types import SimpleNamespace

import pytest
from chem_compute_core._ester import interaction_analysis as interaction
from chem_compute_core._ester import multiwfn_resources as resources
from chem_compute_core._ester import orbitals
from chem_compute_core._ester import surface_analysis as surface
from chem_compute_core._ester.analysis_result_wire import sha256_file
from test_ester_domain_transport import _session
from test_ester_fchk_reference import FCHK
from test_ester_grid_surface import RAW
from test_ester_source_integrity import GRID

SETTINGS = b"""nthreads=1
RDG_maxrho=0.05
IRI_rhocut=5E-05
IGMvdwscl=0
uservar=0
atomdenscut=1
expcutoff=-40
ispecial=0
igenP=1
"""


@pytest.mark.parametrize("kind", ["orbital", "surface", "interaction"])
def test_resource_replay_rejects_changed_binary_and_settings_before_recovery(tmp_path, kind):
    # Non-executable local placeholders. Only planning and grant validation run.
    executable = tmp_path / "program"
    executable.write_bytes(b"test binary identity")
    settings = tmp_path / "settings.ini"
    settings.write_bytes(SETTINGS)
    path = tmp_path / "h2.fchk"
    path.write_text(FCHK)
    context = dict(
        sourceId="h2",
        sourceRevision=sha256_file(path),
        generation=0,
        jobIndex=None,
        sourceFrameIndex=0,
    )
    source = dict(
        kind="wavefunction",
        context=context,
        sourcePath=str(path),
        sourceId=context["sourceId"],
        sourceRevision=context["sourceRevision"],
    )
    grant = dict(threads=1, memoryBudgetBytes=128 << 20)
    request = dict(
        sessionId="replay",
        executable=str(executable),
        source=source,
        resources=grant,
        workspacePath=str(tmp_path / "session"),
    )
    if kind == "orbital":
        session = orbitals.MultiwfnSession(
            executable, path, GRID, 1, grant["memoryBudgetBytes"], request["workspacePath"]
        )
    else:
        session_class = (
            surface.SurfaceAnalysisSession
            if kind == "surface"
            else interaction.InteractionAnalysisSession
        )
        session = session_class(request)
    try:
        previous = session.resources
        new_grant = dict(
            grant,
            executable=str(executable),
            memoryBudgetBytes=160 << 20,
            settingsRevision=previous["settingsRevision"],
            nativeBinaryIdentity=previous["nativeBinaryIdentity"],
        )
        with pytest.raises(resources.MultiwfnResourceChanged):
            session.apply_resources(dict(new_grant, nativeBinaryIdentity={"fileId": "another"}))
        settings.write_bytes(SETTINGS.replace(b"0.05", b"0.01"))
        with pytest.raises(orbitals.OrbitalError, match="settings"):
            session.apply_resources(new_grant)
        assert session.resources == previous
        settings.write_bytes(SETTINGS)
        if kind != "orbital":
            with pytest.raises(orbitals.OrbitalError):
                session.apply_resources(dict(new_grant, sharedReservedBytes=-1))
            assert session.resources == previous
        session.apply_resources(dict(new_grant, sharedReservedBytes=4096))
        assert session.resources["memoryBudgetBytes"] == 160 << 20
        if kind == "orbital":
            assert session.plan["memoryBudgetBytes"] == 160 << 20
            assert session.process is None
        else:
            result = session.capabilities()
            assert result["resources"]["sharedReservedBytes"] == 4096 and session.native is None
            if kind == "surface":
                assert [
                    r["function"] for r in result["capabilities"] if r["wavefunctionDirect"]
                ] == ["esp", "alie"]
            else:
                assert "igmh" in result["methods"]
                assert session.parameters["RDG_maxrho"] == 0.05
    finally:
        session.close()


def test_point_handoff_requires_exact_order_and_full_interpolation_stencil(tmp_path):
    session, stamp = _session()
    request = dict(stamp=stamp)
    path = tmp_path / "data.cub"
    path.write_text(RAW)
    session.shape = session.mapping = surface.read_scalar_cube(path)
    domain = dict(kind="node-mask", maskBinary=[1] * 8)
    session.source = dict(kind="cube-pair", mapping=dict(fieldMetadata=dict(validDomain=domain)))
    native = SimpleNamespace(work=tmp_path)
    rows = ["0.0000000 0.0000000 0.0000000", "0.5000000 0.5000000 0.5000000"]
    points = tmp_path / "surfptpos.txt"
    points.write_text("2\n" + "\n".join(rows) + "\n")
    mapped = session._point_handoff(native, request)
    first = mapped.read_bytes()
    assert surface.read_surface_vertex_file(mapped, 4096, True)["values"] == [0, 3.5]
    assert native.point_parameters["validPointCount"] == 2
    cache = mapped.rename(tmp_path / "previous.txt")
    session.analysis = dict(vtx=cache, vtxRevision=sha256_file(cache))
    points.write_text("2\n" + "\n".join(reversed(rows)) + "\n")
    with pytest.raises(surface.SurfaceError, match="order"):
        session._point_handoff(native, request, cache)
    points.write_text("2\n" + "\n".join(rows) + "\n")
    domain["maskBinary"][-1] = 0
    with pytest.raises(surface.SurfaceError, match="neighbours"):
        session._point_handoff(native, request, cache)
    domain["maskBinary"][-1] = 1
    cache.write_bytes(first.replace(b"3.500", b"3.600"))
    with pytest.raises(surface.SurfaceError, match="Cached values"):
        session._point_handoff(native, request, cache)
    session.analysis["vtxRevision"] = sha256_file(cache)
    with pytest.raises(surface.SurfaceError, match="differ"):
        session._point_handoff(native, request, cache)
    assert not mapped.exists()
    cache.write_bytes(first)
    session.analysis["vtxRevision"] = sha256_file(cache)
    result = session._point_handoff(native, request, cache)
    assert result.read_bytes() == first
    record = json.loads((tmp_path / "point-handoff.json").read_text())
    assert record["cacheRevision"] == sha256_file(cache)
    assert record["parameters"]["mappedValuesRevision"] == sha256_file(result)
    assert record["parameters"]["mappingDomainRevision"] == sha256_file(
        tmp_path / "mapping-domain.json"
    )
