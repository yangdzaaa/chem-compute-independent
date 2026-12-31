"""Bound, local electronic handoff from existing VASP inputs and observations."""

import hashlib
from pathlib import Path

from _mcp_router_helpers import load_mcp_module
from test_electronic_adsorption import xml


def test_preview_checks_large_sources_once_without_loading_checkpoint_bytes(tmp_path, monkeypatch):
    from chem_compute_vasp.electronic_descriptors import digest_at
    from pymatgen.io.vasp.outputs import Chgcar

    def source(name, body):
        path = tmp_path / name
        path.write_text(body)
        return dict(id=name, path=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    parent = source("vasprun.xml", xml(["H"], -2, 1))
    pot = source("POTCAR", "TITEL = PAW_PBE H 2005\nVRHFIN = H: s1\nEnd of Dataset\n")
    charge = source("CHGCAR", "H\n1\n4 0 0\n0 4 0\n0 0 4\nH\n1\nDirect\n0 0 0\n\n1 1 2\n1 1\n")
    charge.pop("id")
    next_step = dict(
        directory="03_计算/bands", target="bands", potcar=pot, charge=charge,
        kpath="line\n20\nLine-mode\nreciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n",
    )
    request = dict(workdir=str(tmp_path), analysis_batch=dict(samples=[dict(parent, next=next_step)]))
    call = load_mcp_module("servers.electronic_post").electronic_prepare_followup
    seen = []
    digest = hashlib.file_digest
    read = Path.read_bytes

    def count(handle, *args, **kwargs):
        seen.append(Path(handle.name).name)
        return digest(handle, *args, **kwargs)

    def checked(path):
        assert path.name != "CHGCAR"
        return read(path)

    digest_at.cache_clear()
    monkeypatch.setattr(hashlib, "file_digest", count)
    monkeypatch.setattr(Path, "read_bytes", checked)
    result = call(request)
    assert result["ready_inputs"] == 1, result
    assert seen.count("CHGCAR") == seen.count("vasprun.xml") == 1
    assert not (tmp_path / next_step["directory"]).exists()
    parse = Chgcar.from_file

    def changed(path):
        data = parse(path)
        Path(path).write_text("changed while reading")
        return data

    monkeypatch.setattr(Chgcar, "from_file", changed)
    refused = call(request)
    assert "source_changed_during_read" in refused["records"][0]["preparation"]["blockers"]
