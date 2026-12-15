import pytest
from chem_compute_core.molecular_analysis import HARTREE_EV, result_document, tables


def doc(h, charge, ev=0, **kwargs):
    return result_document(
        dict(
            atomnos=[8] + [1] * h,
            charge=charge,
            freeenergy=ev / HARTREE_EV,
            temperature=298.15,
            **kwargs,
        ),
        engine="orca",
        source={"id": str(ev)},
    )


def test_tables_entropy_and_nmr():
    d = doc(2, 0, vibfreqs=[30, 200, 400], ccenergies=[-20], nmrtensors={"0": {"isotropic": 125}})
    r = tables(d, qh_cutoff_cm1=100, rrho_confirmed=True, shielding_references_ppm={"O": 135})
    assert r["electronic_energies_ev"]["ccenergies"] == [-20]
    assert r["chemical_shifts"][0]["shift_ppm"] == 10
    q = r["thermochemistry"]["quasi_harmonic"]
    assert q["affected_cm1"] == [30] and q["delta_g_hartree"] > 0
    assert d["data"]["freeenergy"] == 0
    with pytest.raises(ValueError):
        tables(d, qh_cutoff_cm1=100)
    with pytest.raises(ValueError):
        tables(doc(2, 0, vibfreqs=[-2]), qh_cutoff_cm1=100, rrho_confirmed=True)


@pytest.mark.parametrize(
    "kind,h,q,e,p,key,value",
    [
        ("pka", 1, -1, 0, -1, "pka", 1 + 0.1 / 0.05915935),
        ("reduction", 2, -1, 1, 0, "reduction_potential_v", 0.9),
        ("pcet", 3, 0, 1, 1, "reduction_potential_v", 0.9 - 0.05915935),
    ],
)
def test_cycles(kind, h, q, e, p, key, value):
    args = dict(
        kind=kind,
        final=doc(h, q, 0.1),
        reference_initial=doc(2, 0),
        reference_final=doc(h, q),
        electrons=e,
        protons=p,
        reference_value=1,
        solvent="water",
        standard_state="1M",
        reference_label="test",
    )
    if kind == "pcet":
        args.update(reference_ph=6, ph=7)
    assert tables(doc(2, 0), exchange=args)["thermochemistry"]["exchange"][key] == pytest.approx(
        value
    )
    args["final"] = doc(h, q + 1)
    with pytest.raises(ValueError, match="imbalance"):
        tables(doc(2, 0), exchange=args)
