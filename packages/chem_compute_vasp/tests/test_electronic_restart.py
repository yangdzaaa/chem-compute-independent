from __future__ import annotations

import ast
import hashlib
import struct
from pathlib import Path

import pytest
from chem_compute_vasp.electronic_restart import validate_restart
from chem_compute_vasp.neb_observation import parse_neb_structure_fingerprint
from chem_compute_vasp.parse import _parse_contcar_text

from chem_compute_vasp import checkpoint_probe

POSCAR = "H\n1\n5 0 0\n0 5 0\n0 0 5\nH\n1\nDirect\n0 0 0\n"


def wave(path, *, truncate=False):
    data = bytearray(4 * 128)
    struct.pack_into("<3d", data, 0, 128, 1, 45200)
    struct.pack_into("<12d", data, 128, 1, 1, 300, 5, 0, 0, 0, 5, 0, 0, 0, 5)
    path.write_bytes(data[:-1] if truncate else data)


def test_wavecar_header_dimensions_hash_and_truncation(tmp_path):
    path = tmp_path / "WAVECAR"
    wave(path)
    (tmp_path / "OUTCAR").write_text("NKPTS = 1 NBANDS = 1\n")
    metadata = checkpoint_probe.inspect_directory(str(tmp_path), ["WAVECAR"])
    assert metadata["WAVECAR"]["nbands"] == 1
    assert validate_restart("ENCUT=300\nISPIN=1\n", POSCAR, metadata, "wavefunction") == {
        "ISTART": 1,
        "ICHARG": 0,
        "NBANDS": 1,
    }
    wave(path, truncate=True)
    with pytest.raises(ValueError, match="truncated"):
        checkpoint_probe.inspect_directory(str(tmp_path), ["WAVECAR"])


def test_charge_grid_and_explicit_restart(tmp_path):
    path = tmp_path / "CHGCAR"
    path.write_text(POSCAR + "\n2 1 1\n1.0 2.0\n")
    metadata = {"CHGCAR": checkpoint_probe.inspect_file(str(path), "CHGCAR")}
    assert validate_restart("ENCUT=300", POSCAR, metadata, "charge") == {"ISTART": 0, "ICHARG": 1}
    path.write_text(POSCAR + "\n2 1 1\n1.0\n")
    with pytest.raises(ValueError, match="truncated"):
        checkpoint_probe.inspect_file(str(path), "CHGCAR")


@pytest.mark.parametrize(
    "incar,error",
    [
        ("ENCUT=400", "parameters"),
        ("ENCUT=300; ISIF=3", "fixed_cell"),
        ("ENCUT=300; LSORBIT=.TRUE.", "specialized"),
        ("ENCUT=300; NBANDS=2", "nbands"),
    ],
)
def test_checkpoint_incompatible_settings_rejected(tmp_path, incar, error):
    path = tmp_path / "WAVECAR"
    wave(path)
    metadata = {"WAVECAR": checkpoint_probe.inspect_file(str(path), "WAVECAR")}
    with pytest.raises(ValueError, match=error):
        validate_restart(incar, POSCAR, metadata, "wavefunction")


def test_remote_probe_stays_python36_compatible():
    ast.parse(Path(checkpoint_probe.__file__).read_text(), feature_version=(3, 6))


@pytest.mark.parametrize("scale,volume", [("-8", 8.0), ("2 3 4", 48.0)])
def test_scaled_chgcar_and_contcar_match_geometry_with_empty_comment(tmp_path, scale, volume):
    geometry = f"\n{scale}\n2 1 0\n0 1 0\n0 0 1\nH\n1\nDirect\n0 0 0\n"
    path = tmp_path / "CHGCAR"
    path.write_text(geometry + "\n2 1 1\n1 2\n")
    metadata = {"CHGCAR": checkpoint_probe.inspect_file(str(path), "CHGCAR")}
    assert _parse_contcar_text(geometry)["cell_volume_angstrom3"] == pytest.approx(volume)
    assert parse_neb_structure_fingerprint(geometry, source_file="POSCAR") is not None
    # validate_restart uses ASE's VASP reader, independently of the portable probe.
    assert validate_restart("ISPIN=1", geometry, metadata, "charge")["ICHARG"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        POSCAR.replace("\n1\n5", "\n0\n5"),
        POSCAR.replace("\n1\n5", "\n1 -1 2\n5"),
        POSCAR.replace("\n1\n5", "\nnan\n5"),
        POSCAR.replace("0 0 5", "0 0"),
        POSCAR.replace("0 0 5", "5 0 0"),
        POSCAR.replace("0 0 0", "0 0 nan Fe3"),
        POSCAR.replace("0 0 0", "0 0 1e999"),
        POSCAR.replace("0 0 0", "0 0"),
    ],
)
def test_invalid_structure_is_not_checkpoint_or_image_evidence(tmp_path, bad):
    path = tmp_path / "CHGCAR"
    path.write_text(bad + "\n2 1 1\n1 2\n")
    assert not _parse_contcar_text(bad)["valid"]
    assert parse_neb_structure_fingerprint(bad, source_file="POSCAR") is None
    with pytest.raises(ValueError):
        checkpoint_probe.inspect_file(str(path), "CHGCAR")


def test_spin_grid_ion_values_are_not_charge_or_a_partial_third_grid(tmp_path):
    first = POSCAR + "\n2 1 1\n1.0 2.0\naugmentation occupancies 1 2\n0.1 0.2\n"
    second = "2 1 1\n0.0 0.1\naugmentation occupancies 1 2\n0.1 0.1\n"
    path = tmp_path / "CHGCAR"
    path.write_text(first + "   -0.0030000\n" + second)
    details = checkpoint_probe.inspect_file(str(path), "CHGCAR")
    assert details["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert details["density_grids"] == 2 and details["augmentation_blocks"] == 2
    assert validate_restart("ISPIN=2", POSCAR, {"CHGCAR": details}, "charge")["ICHARG"] == 1
    for tail in ("0.0\n", "0.1 0.2\n" + second, "0.0\n2 1 1\n0.1 0.2\n", "nan\n" + second):
        path.write_text(first + tail)
        with pytest.raises(ValueError):
            checkpoint_probe.inspect_file(str(path), "CHGCAR")


def test_charge_augmentation_and_magnetization_are_complete(tmp_path):
    path = tmp_path / "CHGCAR"
    density = POSCAR + "\n2 1 1\n1.0 2.0\naugmentation occupancies 1 2\n0.1 0.2\n"
    path.write_text(density + "\n2 1 1\n0.1 0.2\naugmentation occupancies 1 2\n0.3 0.4\n")
    details = checkpoint_probe.inspect_file(str(path), "CHGCAR")
    assert details["augmentation_blocks"] == 2
    assert validate_restart("ISPIN=2", POSCAR, {"CHGCAR": details}, "charge")["ICHARG"] == 1
    with pytest.raises(ValueError, match="magnetization"):
        validate_restart("ISPIN=1", POSCAR, {"CHGCAR": details}, "charge")
    path.write_text(density + "\n2 1 1\n0.1\n")
    with pytest.raises(ValueError, match="truncated"):
        checkpoint_probe.inspect_file(str(path), "CHGCAR")
    path.write_text(density + "augmentation occupancies 1 2\n0.3\n")
    with pytest.raises(ValueError, match="truncated"):
        checkpoint_probe.inspect_file(str(path), "CHGCAR")


def test_fixed_density_review_stops_before_payload_and_rejects_changed_header(tmp_path, monkeypatch):
    from chem_compute_vasp.electronic_restart import fixed_density_geometry

    from chem_compute_vasp import electronic_field

    path = tmp_path / "CHGCAR"
    header = POSCAR + "\n2 1 1\n"
    path.write_text(header + "1 1\n")
    (tmp_path / "POSCAR").write_text(POSCAR)
    parse = electronic_field.read_grid_header
    reads = []

    def observe(stream):
        result = parse(stream)
        reads.append(stream)
        if len(reads) > 1:
            path.write_text(header.replace("0 0 5", "0 0 15") + "1 1\n")
        assert stream.tell() == len(header)
        return result

    monkeypatch.setattr(electronic_field, "read_grid_header", observe)
    assert fixed_density_geometry(tmp_path)["status"] == "matched"
    assert fixed_density_geometry(tmp_path)["status"] == "unverified"
    assert len(reads) == 2 and all(stream.closed for stream in reads)
