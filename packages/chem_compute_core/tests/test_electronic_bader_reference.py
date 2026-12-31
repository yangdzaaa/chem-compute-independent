"""A hash identifies a file, not the grid to which its field belongs."""

from hashlib import sha256
from unittest.mock import Mock

import pytest
from _mcp_router_helpers import load_mcp_module

_HEADER = "pair\n1\n3 0 0\n1 4 0\n0 0 8\nH O\n1 1\nDirect\n0 0 .25\n.3 .4 .65\n\n"
_REF = _HEADER + "2 1 1\n8.0 10.0\n"


def test_bader_only_launches_on_aligned_native_reference(tmp_path, monkeypatch):
    post = load_mcp_module("servers.electronic_post")
    primary = tmp_path / "CHGCAR"
    primary.write_text(_HEADER + "2 1 1\n6.0 8.0\n")
    reference = tmp_path / "CHGCAR_sum"

    def simulate(**kwargs):
        assert kwargs["command"][1:] == ["CHGCAR", "-ref", str(reference)]
        (tmp_path / "ACF.dat").write_text(
            "1 0 0 2 0.6 1 3\n2 1.3 1.6 5.2 6.4 2 1\nVACUUM CHARGE: 0\nNUMBER OF ELECTRONS: 7\n"
        )
        return {"status": "completed"}

    run = Mock(side_effect=simulate)
    monkeypatch.setattr(post, "run_process", run)

    def check(raw):
        reference.write_text(raw)
        ref = dict(id="ae", path=reference.name, source_sha256=sha256(raw.encode()).hexdigest())
        return post.bader_run_and_parse(dict(workdir=str(tmp_path), reference_density=ref))

    for text, code in [
        (_REF.replace("2 1 1", "1 2 1"), "grid"),
        (_REF.replace("1 4 0", "2 4 0"), "lattice"),
        (_REF.replace(".25", ".28"), "positions"),
        (_REF.replace("H O", "O H"), "elements"),
    ]:
        rejected = check(text)
        assert rejected["status"] == "BLOCK"
        assert rejected["reason"] == f"bader_reference_{code}_mismatch"
    run.assert_not_called()

    permuted = _REF.replace("H O", "O H").replace("0 0 .25\n.3 .4 .65", "1.3 .4 .65\n0 0 -.75")
    result = check(permuted)
    assert result["status"] == "ok"
    summary = result["summary"]
    assert summary["basin_electrons"] == [0.6, 6.4]
    evidence = summary["reference_density"]
    assert evidence["alignment"]["site_order"] == "permuted"
    assert evidence["alignment"]["elements_verified"]
    assert not evidence["same_run_verified"]
    assert not result["scientifically_qualified"]
    legacy = check(_REF.replace("H O\n", ""))
    assert legacy["status"] == "ok"
    assert not legacy["summary"]["reference_density"]["alignment"]["elements_verified"]
    other = check("cube\nreference density\n1 0 0 0\n2 1 0 0\n1 0 1 0\n1 0 0 1\n1 1 0 0 0\n1 1\n")
    assert other["summary"]["reference_density"]["alignment"]["scope"] == "not_checked"
    assert run.call_count == 3

    def changed(**kwargs):
        receipt = simulate(**kwargs)
        primary.write_text("changed")
        return receipt

    run.side_effect = changed
    with pytest.raises(ValueError, match="source_changed_during_read"):
        check(_REF)
