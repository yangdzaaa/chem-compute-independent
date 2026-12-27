import pytest
from chem_compute_gaussian.toolkit import render_gaussian_input

A = "C 0 0 0\nO 2.8 0 0\nH 1.08 0 0"
B = "O 2.8 0 0\nH 1.85 0 0\nC 0 0 0"
T = "C 0 0 0\nO 2.8 0 0\nH 1.4 0 0"


@pytest.mark.parametrize("kind", ["qst2", "qst3"])
def test_qst_geometry_order(kind):
    n = int(kind[-1])
    args = dict(
        coordinates=A,
        charge=0,
        multiplicity=2,
        sections=[B, T][: n - 1],
        atom_maps=[[2, 0, 1], [0, 1, 2]][: n - 1],
    )
    text = render_gaussian_input(kind, args).text
    assert "--Link1--" not in text
    assert text.count("\n0 2\n") == n
    assert text.index("H 1.08") < text.index("H 1.85")
    assert "\nC 0.0 0.0 0.0\nO 2.8 0.0 0.0\nH 1.85" in text
    if n == 3:
        assert text.index("H 1.85") < text.index("H 1.4")
    for bad in [
        dict(sections=[]),
        dict(atom_maps=[]),
        dict(multiplicity=1),
        dict(multiplicity=0),
        dict(route="opt"),
        dict(route=f"#p HF/STO-3G Opt=({kind},TS)"),
        dict(route=f"#p HF/STO-3G Opt={kind} Geom=AllCheck"),
        dict(route=f"#p HF/STO-3G Opt=({kind},Restart)"),
        dict(route="#p HF/STO-3G Opt=(QST2,QST3)"),
        dict(route=f"#p HF/STO-3G Opt={kind} Opt=Tight"),
        dict(atom_maps=[[2, 0, 0]] * (n - 1)),
    ]:
        with pytest.raises(ValueError):
            render_gaussian_input(kind, {**args, **bad})
