import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import pytest
from chem_compute_vasp.render_ovito import _require_ovito_profile

import chem_compute_vasp as vasp
from chem_compute_vasp import render_ovito


def test_native_tilted_cell_faces_render_on_the_same_side_as_the_manifest(tmp_path):
    if find_spec("ovito") is None:
        pytest.skip("native OVITO unavailable")
    python = Path(sys.executable)
    profile = render_ovito.probe_ovito_render_profile(python)
    source = tmp_path / "POSCAR"
    # The signed round-off at x=0 used to wrap Cu onto the opposite face.
    source.write_text(
        "Cu slab\n1\n5.4 0 -5.4\n0 5.4 -5.4\n0 0 43.2\nCu\n3\nDirect\n"
        "0 0 0.5\n-1e-15 0.3333333333333333 0.5\n0.6666666666666666 0 0.5\n",
        encoding="utf-8",
    )
    folder = tmp_path / "output"
    request = vasp.RawVaspRenderRequest.create(
        raw_source=source, output_directory=folder,
        profile=profile.for_system_kind("slab", surface_normal=(1.0, 1.0, 1.0)),
    )
    render_ovito.render_ovito_raw_vasp(request, python_executable=python)
    for view in profile.required_view_ids:
        assert (folder / f"{view}.png").is_file()


@pytest.mark.parametrize(
    "changes",
    [
        {"parser_version": "3.15.5"},
        {"renderer_version": "3.15.5"},
        {"profile_id": "vasp.structure-review.ovito-tachyon.v1"},
        {"atom_radius_angstrom": 1.1},
    ],
)
def test_compatibility_profile_cannot_relabel_version_or_change_render_policy(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    profile = vasp.OVITO_INTEL_MAC_RENDER_PROFILE.for_system_kind("neb")
    raw = tmp_path / "POSCAR"
    raw.write_text("synthetic profile-validation input")
    output = tmp_path / "output"
    request = vasp.RawVaspRenderRequest.create(
        raw_source=raw, output_directory=output, profile=replace(profile, **changes)
    )
    with pytest.raises(vasp.RenderBackendFailure, match="backend_profile_mismatch:ovito"):
        _require_ovito_profile(request)
    assert not output.exists()


def test_supported_compatibility_profile_preserves_existing_default(tmp_path: Path) -> None:
    raw = tmp_path / "POSCAR"
    raw.write_text("synthetic profile-validation input")
    for profile in (vasp.OVITO_RENDER_PROFILE, vasp.OVITO_INTEL_MAC_RENDER_PROFILE):
        request = vasp.RawVaspRenderRequest.create(
            raw_source=raw,
            output_directory=tmp_path / profile.profile_id,
            profile=profile.for_system_kind("slab"),
        )
        _require_ovito_profile(request)
    assert vasp.OVITO_RENDER_PROFILE.parser_version == "3.15.5"
    assert vasp.OVITO_INTEL_MAC_RENDER_PROFILE.parser_version == "3.11.3"


@pytest.mark.parametrize(
    ("version", "expected"),
    [("3.11.3", vasp.OVITO_INTEL_MAC_RENDER_PROFILE), ("3.15.5", vasp.OVITO_RENDER_PROFILE)],
)
def test_profile_probe_uses_configured_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, expected: object
) -> None:
    interpreter = tmp_path / "configured-env" / "python"
    probes = []
    monkeypatch.setattr(
        render_ovito,
        "_probe_package_versions",
        lambda path, names: probes.append((path, names)) or {"ovito": version},
    )
    assert render_ovito.probe_ovito_render_profile(interpreter) == expected
    assert probes == [(interpreter, ("ovito",))]


def test_unknown_renderer_version_is_not_silently_assigned_a_supported_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(render_ovito, "_probe_package_versions", lambda *_args: {"ovito": "3.99.0"})
    with pytest.raises(vasp.RenderBackendFailure, match="unsupported_ovito_runtime_version"):
        render_ovito.probe_ovito_render_profile(Path("unused"))
