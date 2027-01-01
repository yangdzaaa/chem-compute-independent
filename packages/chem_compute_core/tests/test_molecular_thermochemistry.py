import pytest
from chem_compute_core.molecular_analysis import HARTREE_EV, result_document, tables


def test_absolute_solution_analytic_limits():
    from chem_compute_core.molecular_thermochemistry import reservoir_exchange

    ref = dict(
        label="analytical",
        source="zero energy test",
        standard_state="1M",
        solvent="water",
        temperature_k=298.15,
        proton_ev_at_ph_zero=0,
        electron_ev_at_zero_v=0,
    )
    a = dict(atomnos=[8, 1], charge=0, freeenergy=0)
    b = dict(atomnos=[8], charge=-1, freeenergy=0)
    kw = dict(reference=ref, temperature_k=298.15, solvent="water")
    assert reservoir_exchange(a, b, kind="pka", electrons=0, protons=-1, **kw)["pka"] == 0
    c = dict(atomnos=[8], charge=0, freeenergy=0)
    assert reservoir_exchange(c, a, kind="pcet", electrons=1, protons=1, ph=1, **kw)[
        "reduction_potential_v"
    ] == pytest.approx(-0.05915935, abs=1e-7)
    with pytest.raises(ValueError):
        reservoir_exchange(b, a, kind="pcet", electrons=1, protons=1, ph=1, **kw)
    for field, incompatible in (("temperature_k", 350), ("solvent", "methanol"), ("standard_state", "1atm")):
        wrong = dict(kw, reference=dict(ref, **{field: incompatible}))
        with pytest.raises(ValueError, match="absolute_reference_mismatch:" + field):
            reservoir_exchange(a, b, kind="pka", electrons=0, protons=-1, **wrong)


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


def test_conformer_graph_check_requires_optional_rdkit(monkeypatch):
    import sys

    from chem_compute_core.molecular_candidates import candidates

    monkeypatch.setitem(sys.modules, "rdkit", None)
    with pytest.raises(ValueError, match="rdkit_required_for_conformer_geometry"):
        next(candidates(b"2\n\nH 0 0 0\nH 0.74 0 0\n", {"smiles": "[H][H]"}))
