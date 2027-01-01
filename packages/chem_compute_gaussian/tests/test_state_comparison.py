"""Fixed-geometry spin comparisons through the registered Gaussian domain adapter."""

from pathlib import Path

import pytest


def hydrogen(mult=1, *, energy="-1.1", spin=None, route="SP", extra="", length=0.74):
    s2 = (mult * mult - 1) / 4 if spin is None else spin
    return f"""#p UHF/STO-3G {route}

Charge = 0 Multiplicity = {mult}
{(mult+1)//2} alpha electrons {1-(mult-1)//2} beta electrons
 Standard orientation:
 ------------------------
 Center  Atomic Atomic Coordinates (Angstroms)
 Number  Number Type X Y Z
 ------------------------
 1 1 0 0.0 0.0 0.0
 2 1 0 0.0 0.0 {length}
 ------------------------
 SCF Done: E(UHF) = {energy} A.U. after 10 cycles
 S**2 before annihilation {s2}, after {s2}
{extra}
 Normal termination of Gaussian 16
"""


def orca(mult=1, *, energy="-1.1", extra="", route="SP", length=0.74):
    return f"""! UHF STO-3G {route}
Total Charge Charge .... 0
Multiplicity Mult .... {mult}
Number of Electrons NEL .... 2
Hartree-Fock type HFTyp .... UHF
CARTESIAN COORDINATES (ANGSTROEM)
--------------------------------
H 0 0 0
H 0 0 {length}

*** SCF CONVERGED AFTER 5 CYCLES ***
Expectation value of <S**2> : {(mult * mult - 1) / 4}
FINAL SINGLE POINT ENERGY {energy}
{extra}
****ORCA TERMINATED NORMALLY****
"""


def setup(root, reader):
    (root / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0.74 0 0\n")
    engine = "gaussian" if reader is hydrogen else "orca"
    states = []
    for n, m in enumerate((1, 3)):
        path = root / f"state{n}.log"
        path.write_text(reader(m, energy=("-1.1", "-0.8")[n]))
        states.append(dict(id=f"m{m}", charge=0, multiplicity=m,
                           source=dict(engine=engine, path=path.name, role="single_point")))
    return dict(project_root=str(root), geometry_path="h2.xyz", candidates=states,
                model=dict(method="UHF", basis="STO-3G", environment="gas"),
                spin_tolerance=0.05, max_rmsd_angstrom=0.0001)


@pytest.fixture
def compare(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "tools/mcp"))
    from servers.gaussian_state_tools import compare_states

    return compare_states


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_verified_pairs_report_right_minus_left_only_for_matching_charge(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    args["candidates"].extend([
        dict(id="cation", charge=1, multiplicity=2),
        dict(id="forbidden", charge=1, multiplicity=1),
        dict(id="open", charge=0, multiplicity=3),
    ])
    result = compare(args)
    assert result["comparable_pairs"] == 1
    assert result["pairs"][0]["delta_e_hartree"] == pytest.approx(0.3)
    assert result["pairs"][1]["reason"] == "different_charge_requires_electron_reservoir"
    assert [r["status"] for r in result["candidates"]] == [
        "verified", "verified", "unknown", "incompatible", "unknown",
    ]
    assert result["ground_state"] is None and not result["publication_ready"]


@pytest.mark.parametrize(("reader", "change", "issue"), [
    (hydrogen, lambda x: x.replace("2 alpha", "1 alpha"), "occupation_multiplicity_mismatch"),
    (orca, lambda x: x.replace("NEL .... 2", "NEL .... 4"), "electron_count_mismatch"),
    (orca, lambda x: x.replace("HFTyp .... UHF", "HFTyp .... RHF"), "reference_spin_mismatch"),
    (hydrogen, lambda x: x.replace("UHF/", "RHF/"), "scf_method_not_confirmed"),
    (orca, lambda x: x.replace("! UHF", "! B3LYP"), "method_or_basis_not_confirmed"),
    (orca, lambda x: x.replace("! UHF", "! UHF CPCM(Water)"), "unexpected_solvation"),
    (hydrogen, lambda x: x.replace(" SP", " SP SCRF=(SMD,Solvent=Water)"), "unexpected_solvation"),
    (orca, lambda x: x.replace("SCF CONVERGED AFTER", "SCF NOT CONVERGED AFTER"), "scf_unconverged"),
    (orca, lambda x: x.replace("SCF CONVERGED AFTER", "unknown"), "scf_evidence_missing"),
    (hydrogen, lambda x: x.replace(" Normal", " Convergence failure\n Normal"), "scf_unconverged"),
    (hydrogen, lambda x: x.replace("2.0, after", "3.0, after"), "spin_contamination_outside_tolerance"),
    (orca, lambda x: x.replace("0.74", "0.8"), "fixed_geometry_mismatch"),
    (hydrogen, lambda x: x.split(" Normal")[0], "incomplete_or_failed_job"),
    (orca, lambda x: x.replace("****ORCA", "THE OPTIMIZATION DID NOT CONVERGE\n****ORCA"),
     "optimization_unconverged"),
])
def test_incompatibility_retains_independent_candidate(tmp_path, compare, reader, change, issue):
    args = setup(tmp_path, reader)
    path = tmp_path / "state1.log"
    path.write_text(change(path.read_text()))
    result = compare(args)
    assert "delta_e_hartree" not in result["pairs"][0]
    assert result["candidates"][0]["status"] == "verified"
    assert issue in result["candidates"][1]["blockers"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_last_job_not_prefix_and_no_stale_spin(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    step = args["candidates"][0]["source"]
    path = tmp_path / step["path"]
    first = path.read_text()
    separator = "--Link1--\n" if reader is hydrogen else "INPUT FILE\n"
    path.write_text(first + separator + reader(3, energy="-0.7"))
    row = compare(args)["candidates"][0]
    assert "electronic_state_mismatch" in row["blockers"]
    assert row["source"]["energy_hartree"] == -0.7
    step["segment_index"] = 0
    assert compare(args)["comparable_pairs"] == 1
    step["segment_index"] = 1
    path.write_text(first + separator + reader().replace("S**2", "unknown"))
    assert "spin_evidence_or_tolerance_missing" in compare(args)["candidates"][0]["blockers"]
    step["sha256"] = "0" * 64
    assert compare(args)["candidates"][0]["blockers"] == ["state_input_sha256_mismatch"]


def mulliken(a, b):
    return f""" Mulliken charges and spin densities:
 1 2
 1 H 0.0 {a}
 2 H 0.0 {b}
 Sum of Mulliken charges = 0.0 0.0"""


@pytest.mark.parametrize(("moments", "expected"), [
    ((0.001, -0.001), "collapse_suspected"),
    ((0.9, -0.9), "matches_requested_signs"),
    ((-0.9, 0.9), "reversed_spin_axis"),
])
def test_local_signs_are_diagnostic_not_ground_state_evidence(tmp_path, compare, moments, expected):
    args = setup(tmp_path, hydrogen)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [{"atom": 0, "sign": 1}, {"atom": 1, "sign": -1}]
    (tmp_path / "state0.log").write_text(hydrogen(extra=mulliken(*moments)))
    result = compare(args)
    assert result["candidates"][0]["source"]["local_state"] == expected
    assert result["comparable_pairs"] == int(expected == "matches_requested_signs")


def gaussian_scan():
    raw = hydrogen(route="Opt=ModRedundant", extra=""" on scan point 2 out of 2
 Optimization completed.
 Summary of Optimized Potential Surface Scan
 1 2
 Eigenvalues -- -1.00 -1.10
 R1 0.60 0.74
""")
    body = raw[raw.index(" Standard orientation"):raw.index(" on scan point 2")]
    initial = body.replace("0.74", "0.60").replace("-1.1 A.U.", "-1.0 A.U.")
    return raw.replace(body, initial + " on scan point 1 out of 2\n Optimization completed.\n" + body)


def orca_scan():
    raw = orca(route="Opt")
    pre, coords = raw.split("CARTESIAN COORDINATES")
    cycle, end = coords.split("****ORCA")
    step = "CARTESIAN COORDINATES" + cycle + "THE OPTIMIZATION HAS CONVERGED\n"
    return (pre + "RELAXED SURFACE SCAN STEP 1\n" + step.replace("0.74", "0.6")
            + "RELAXED SURFACE SCAN STEP 2\n" + step + "****ORCA" + end)


def restart(reader):
    if reader is hydrogen:
        return hydrogen(route="Freq Geom=AllCheck Guess=Read", extra=" Frequencies --   -115.5")
    return orca(route="Freq MOREAD", extra="VIBRATIONAL FREQUENCIES\n5: -115.5 cm**-1\nNORMAL MODES")


@pytest.mark.parametrize(("reader", "scan"), [(hydrogen, gaussian_scan), (orca, orca_scan)])
def test_scan_to_restart_checks_endpoint_and_frequency_identity(tmp_path, compare, reader, scan):
    args = setup(tmp_path, reader)
    row = args["candidates"][0]
    parent = row["source"]
    parent.update(role="scan_endpoint", scan_points=2)
    path = tmp_path / parent["path"]
    path.write_text(scan())
    result = compare(args)
    assert result["candidates"][0]["blockers"] == []
    assert result["candidates"][0]["source"]["scan_endpoint"]["energy_hartree"] == -1.1
    child = dict(engine=parent["engine"], path="restart.log", role="frequency")
    row["source"] = child
    child_path = tmp_path / child["path"]
    child_path.write_text(restart(reader))
    assert "restart_parent_missing" in compare(args)["candidates"][0]["blockers"]
    row["parent"] = parent
    result = compare(args)
    assert result["candidates"][0]["blockers"] == []
    assert result["candidates"][0]["source"]["imaginary_count"] == 1
    assert result["comparable_pairs"] == 1
    parent["scan_points"] = 3
    assert "scan_endpoint_count_unverified" in compare(args)["candidates"][0]["blockers"]
    parent["scan_points"] = 2
    path.write_text(scan().replace("0.74", "0.84"))
    assert "fixed_geometry_mismatch" in compare(args)["candidates"][0]["blockers"]
    path.write_text(scan())
    child_path.write_text(restart(reader).replace("-115.5", "*****"))
    assert "frequency_evidence_incomplete" in compare(args)["candidates"][0]["blockers"]


@pytest.mark.parametrize(("reader", "scan"), [(hydrogen, gaussian_scan), (orca, orca_scan)])
def test_scan_requires_printed_convergence_at_all_points(tmp_path, compare, reader, scan):
    args = setup(tmp_path, reader)
    step = args["candidates"][0]["source"]
    step.update(role="scan_endpoint", scan_points=2)
    done = "Optimization completed." if reader is hydrogen else "THE OPTIMIZATION HAS CONVERGED"
    (tmp_path / step["path"]).write_text(scan().replace(done, "", 1))
    assert "scan_point_convergence_unverified" in compare(args)["candidates"][0]["blockers"]


def test_gaussian_scan_checks_last_printed_energy_without_assuming_precision(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    step = args["candidates"][0]["source"]
    step.update(role="scan_endpoint", scan_points=2)
    (tmp_path / step["path"]).write_text(gaussian_scan().replace("= -1.1 A.U.", "= -1.10004 A.U."))
    assert "scan_endpoint_energy_mismatch" in compare(args)["candidates"][0]["blockers"]
    step["scan_energy_tolerance_hartree"] = 0.00005
    assert compare(args)["comparable_pairs"] == 1


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_parent_must_be_earlier_and_have_same_model(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    row = args["candidates"][0]
    row["parent"] = row["source"].copy()
    assert "parent_must_precede_current_job" in compare(args)["candidates"][0]["blockers"]
    row["parent"]["path"] = "parent.log"
    (tmp_path / "parent.log").write_text(reader(route="SP NoSymm"))
    assert "parent_model_or_reference_mismatch" in compare(args)["candidates"][0]["blockers"]


def test_two_close_but_distinct_geometries_are_not_silently_paired(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    (tmp_path / "state0.log").write_text(hydrogen(length=0.74015))
    (tmp_path / "state1.log").write_text(hydrogen(3, length=0.73985))
    result = compare(args)
    assert all(row["status"] == "verified" for row in result["candidates"])
    assert result["pairs"][0]["reason"] == "pair_geometry_mismatch"


@pytest.mark.parametrize("reverse", [True, False])
def test_same_pattern_or_reversed_singlet_not_two_distinct_states(tmp_path, compare, reverse):
    args = setup(tmp_path, hydrogen)
    args["local_spin_threshold"] = 0.1
    for index, row in enumerate(args["candidates"]):
        sign = -1 if index and reverse else 1
        row.update(multiplicity=1, local_spins=[dict(atom=0, sign=sign), dict(atom=1, sign=-sign)])
        (tmp_path / row["source"]["path"]).write_text(
            hydrogen(energy=str(-1.1 + index / 10), extra=mulliken(sign, -sign))
        )
    assert compare(args)["pairs"][0]["reason"] == "distinct_state_character_unverified"


def test_invalid_project_input_or_partial_digest_never_authorizes_a_pair(tmp_path, compare):
    root = tmp_path / "project"
    root.mkdir()
    args = setup(root, orca)
    (root / "link.log").symlink_to(tmp_path / "outside.log")
    (tmp_path / "outside.log").write_text(orca())
    row = args["candidates"][0]
    row["source"]["path"] = "link.log"
    assert compare(args)["candidates"][0]["blockers"] == ["state_input_outside_project_or_not_file"]
    args["geometry_sha256"] = "f" * 64
    result = compare(args)
    assert result["status"] == "BLOCK" and result["side_effect_level"] == "P0_readonly"
    assert result["blockers"] == ["state_input_sha256_mismatch"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_geometry_after_final_energy_cannot_replace_scf_geometry(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    sample = reader()
    start, end = (" Standard orientation", " SCF Done:") if reader is hydrogen else (
        "CARTESIAN COORDINATES", "*** SCF CONVERGED"
    )
    frame = sample[sample.index(start):sample.index(end)]
    marker = " Normal" if reader is hydrogen else "****ORCA"
    path = tmp_path / "state0.log"
    path.write_text(sample.replace("0.74", "1.5").replace(marker, frame + marker))
    assert "energy_geometry_mismatch" in compare(args)["candidates"][0]["blockers"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_frequency_input_without_modes_does_not_become_single_point(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    (tmp_path / "state0.log").write_text(reader(route="Freq"))
    assert "job_role_mismatch" in compare(args)["candidates"][0]["blockers"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_printed_local_spin_total_must_match_multiplicity(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [{"atom": 0, "sign": 1}, {"atom": 1, "sign": -1}]
    table = mulliken(0.75, -0.25) if reader is hydrogen else """MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
--------------------
 0 H : 0.0  0.75
 1 H : 0.0 -0.25
Sum of atomic charges = 0.0"""
    (tmp_path / "state0.log").write_text(reader(extra=table))
    assert "local_spin_total_mismatch" in compare(args)["candidates"][0]["blockers"]


def test_spin_migrating_to_other_sites_is_reported_separately_from_collapse(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [{"atom": 0, "sign": 1}, {"atom": 1, "sign": -1}]
    (tmp_path / "h2.xyz").write_text("4\nH4\nH 0 0 0\nH 0.74 0 0\nH 2 0 0\nH 2.74 0 0\n")
    table = mulliken(0.9, -0.01).replace(" Sum", " 3 H 0.0 -0.90\n 4 H 0.0 0.01\n Sum")
    raw = hydrogen(extra=table).replace("1 alpha electrons 1 beta", "2 alpha electrons 2 beta")
    raw = raw.replace(" 0.74\n", " 0.74\n 3 1 0 0 0 2\n 4 1 0 0 0 2.74\n")
    (tmp_path / "state0.log").write_text(raw)
    assert compare(args)["candidates"][0]["status"] == "rearrangement_suspected"


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_spin_line_from_after_termination_is_not_evidence(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    raw = reader(3)
    before, after = raw.split("S**2")
    marker = before.rsplit("\n", 1)[1] + "S**2" + after.splitlines()[0]
    (tmp_path / "state1.log").write_text(raw.replace(marker, "") + marker + "\n")
    assert compare(args)["comparable_pairs"] == 0


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_solvent_names_and_explicit_model_must_agree(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    keyword = "SCRF=(SMD,Solvent=Water)" if reader is hydrogen else "SMD(Water)"
    args["model"].update(environment="water", solvation_model="SMD")
    for index, mult in enumerate([1, 3]):
        (tmp_path / f"state{index}.log").write_text(reader(mult, route=f"SP {keyword}"))
    assert compare(args)["comparable_pairs"] == 1
    (tmp_path / "state0.log").write_text(reader(route=f"SP {keyword} {keyword.replace('Water', 'Methanol')}"))
    assert compare(args)["comparable_pairs"] == 0
    assert compare(args)["candidates"][0]["status"] != "verified"


@pytest.mark.parametrize("comment", [
    'Lattice="1 0 0 0 1 0 0 0 1" pbc="T T T"',
    "Properties=species:S:1:forces:R:3",
])
def test_xyz_must_be_molecular_positions(tmp_path, compare, comment):
    args = setup(tmp_path, orca)
    (tmp_path / "h2.xyz").write_text(f"2\n{comment}\nH 0 0 0\nH 0.74 0 0\n")
    assert compare(args)["status"] == "BLOCK"


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_state_evidence_model_change_cannot_be_hidden_by_same_charge(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    (tmp_path / "state1.log").write_text(reader(3, route="SP TightSCF"))
    assert compare(args)["pairs"][0]["reason"] == "electronic_model_or_reference_mismatch"
    args.pop("spin_tolerance")
    assert "spin_evidence_or_tolerance_missing" in compare(args)["candidates"][1]["blockers"]


def test_orca_reference_word_cannot_stand_in_for_another_functional(tmp_path, compare):
    args = setup(tmp_path, orca)
    for index, mult in enumerate([1, 3]):
        (tmp_path / f"state{index}.log").write_text(orca(mult, route="SP B3LYP"))
    assert compare(args)["comparable_pairs"] == 0
    args["model"]["method"] = "B3LYP"
    assert compare(args)["comparable_pairs"] == 1


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_parent_checks_restart_entry_geometry_not_only_the_last_frame(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    row = args["candidates"][0]
    row["parent"] = row["source"]
    row["source"] = dict(engine=row["parent"]["engine"], role="frequency", path="restart.log")
    raw = restart(reader)
    start, end = (" Standard orientation", " SCF Done:") if reader is hydrogen else (
        "CARTESIAN COORDINATES", "*** SCF CONVERGED"
    )
    frame = raw[raw.index(start):raw.index(end)]
    (tmp_path / "restart.log").write_text(raw.replace(frame, frame.replace("0.74", "1.5") + frame))
    assert "restart_geometry_mismatch" in compare(args)["candidates"][0]["blockers"]


def test_heterogeneous_engines_cannot_mix_even_when_method_and_atoms_match(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    args["candidates"][1]["source"]["engine"] = "orca"
    (tmp_path / "state1.log").write_text(orca(3))
    result = compare(args)
    assert all(row["status"] == "verified" for row in result["candidates"])
    assert result["pairs"][0]["reason"] == "electronic_model_or_reference_mismatch"


def internal_frequency(*, parent_spin=0.0):
    opt = hydrogen(route="Opt Freq", spin=parent_spin, extra=" Optimization completed.\n -- Stationary point found.")
    freq = hydrogen(route="Freq", extra=" Frequencies -- 1200.0")
    freq = freq.replace("#p ", "#p Geom=AllCheck Guess=TCheck SCRF=Check GenChk ")
    return opt + " (Enter /example/l1.exe)\n Link1:  Proceeding to internal job step number  2.\n" + freq


def test_automatic_frequency_checks_the_actual_parent_spin_even_if_omitted(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    path = tmp_path / "state0.log"
    item = args["candidates"][0]
    item["source"]["role"] = "frequency"
    path.write_text(internal_frequency())
    row = compare(args)["candidates"][0]
    assert row["blockers"] == []
    assert row["parent"]["role"] == "optimization"
    assert row["parent"]["segment"]["segment_index"] == 0
    assert row["parent"]["segment"]["end_line"] == len(path.read_text().split(" (Enter")[0].splitlines())
    path.write_text(internal_frequency(parent_spin=1.2))
    row = compare(args)["candidates"][0]
    assert "spin_contamination_outside_tolerance" in row["parent"]["blockers"]
    assert row["status"] == "incompatible"
    item["parent"] = dict(engine="gaussian", path="other.log", role="optimization")
    (tmp_path / "other.log").write_text(internal_frequency().split(" (Enter")[0])
    assert "internal_frequency_parent_mismatch" in compare(args)["candidates"][0]["blockers"]


def test_without_spin_evidence_do_not_infer_that_the_state_collapsed(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [{"atom": 0, "sign": 1}, {"atom": 1, "sign": -1}]
    raw = hydrogen(extra=mulliken(0.0, 0.0)).replace("S**2", "")
    (tmp_path / "state0.log").write_text(raw)
    row = compare(args)["candidates"][0]
    assert row["source"]["local_state"] == "unknown" and row["status"] == "unknown"


def test_printed_scf_energy_requires_a_new_orientation_after_a_new_optimization_cycle(tmp_path, compare):
    args = setup(tmp_path, orca)
    raw = orca(route="Opt")
    raw = raw.replace("****ORCA", """THE OPTIMIZATION HAS CONVERGED
*** SCF CONVERGED AFTER 5 CYCLES ***
Expectation value of <S**2> : 0.0
FINAL SINGLE POINT ENERGY -1.5
****ORCA""")
    args["candidates"][0]["source"]["role"] = "optimization"
    (tmp_path / "state0.log").write_text(raw)
    assert "stationary_geometry_missing" in compare(args)["candidates"][0]["blockers"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_declared_reference_and_populations(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    args["model"]["reference"] = "UHF"
    z = compare(args)
    assert z["comparable_pairs"] == 1
    assert [r["expected_alpha_beta"] for r in z["candidates"]] == [[1, 1], [2, 0]]
    args["model"]["reference"] = "ROHF"
    assert "requested_reference_mismatch" in compare(args)["candidates"][0]["blockers"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_two_distinct_unrestricted_singlet_patterns_can_be_compared(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    args["local_spin_threshold"] = 0.1
    (tmp_path / "h2.xyz").write_text("4\nH4\nH 0 0 0\nH 0.74 0 0\nH 2 0 0\nH 2.74 0 0\n")
    for i, signs in enumerate(((1, -1, 1, -1), (1, 1, -1, -1))):
        row = args["candidates"][i]
        row.update(multiplicity=1, local_spins=[dict(atom=j, sign=s) for j, s in enumerate(signs)])
        if reader is hydrogen:
            table = " Mulliken charges and spin densities:\n 1 2\n"
            table += "".join(f" {j + 1} H 0.0 {s * 0.9}\n" for j, s in enumerate(signs))
            raw = reader(extra=table + " Sum of Mulliken charges = 0.0 0.0", energy=str(-2.2 + i / 1000))
            raw = raw.replace("1 alpha electrons 1 beta", "2 alpha electrons 2 beta")
            raw = raw.replace(" 0.74\n", " 0.74\n 3 1 0 0 0 2\n 4 1 0 0 0 2.74\n")
        else:
            table = "MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS\n---------------\n"
            table += "".join(f" {j} H : 0.0 {s * 0.9}\n" for j, s in enumerate(signs))
            raw = reader(extra=table + "Sum of atomic charges = 0.0", energy=str(-2.2 + i / 1000))
            raw = raw.replace("NEL .... 2", "NEL .... 4").replace(" 0.74\n", " 0.74\nH 0 0 2\nH 0 0 2.74\n")
        (tmp_path / row["source"]["path"]).write_text(raw)
    z = compare(args)
    assert z["pairs"][0]["delta_e_hartree"] == pytest.approx(0.001)
    assert all(r["source"]["local_state"] == "matches_requested_signs" for r in z["candidates"])


def test_gaussian_scan_summary_cannot_reuse_previous_point_energy(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    args["candidates"][0]["source"].update(role="scan_endpoint", scan_points=2)
    raw = gaussian_scan()
    start = raw.index(" Standard orientation", raw.index(" on scan point 1"))
    stop = raw.index(" on scan point 2")
    raw = raw[:start].replace("0.60", "0.74").replace("-1.0 A.U.", "-1.1 A.U.") + raw[stop:]
    (tmp_path / "state0.log").write_text(raw)
    assert "scan_endpoint_unverified" in compare(args)["candidates"][0]["blockers"]


def test_separately_optimized_candidates_must_keep_one_ordered_geometry(tmp_path, compare):
    args = setup(tmp_path, orca)
    for row in args["candidates"]:
        row.pop("source")
    reference, other = args["candidates"]
    reference["geometry_path"] = "h2.xyz"
    other["geometry_path"] = "other.extxyz"
    file = tmp_path / "other.extxyz"
    file.write_text("2\nProperties=species:S:1:pos:R:3\nH 0 0 0\nH 0 0 0.86\n")
    result = compare(args)
    assert result["candidates"][0]["status"] == "unknown"
    assert result["candidates"][1]["status"] == "incompatible"
    assert result["candidates"][1]["geometry_rmsd_angstrom"] == pytest.approx(0.06)
    assert result["candidates"][1]["blockers"] == ["candidate_geometry_mismatch"]
    file.write_text("2\nH2 translated and rotated\nH 2 3 4\nH 2 3 4.74\n")
    assert compare(args)["candidates"][1]["blockers"] == ["output_missing"]
    file.write_text("2\nwrong composition\nH 2 3 4\nF 2 3 4.74\n")
    assert compare(args)["candidates"][1]["blockers"] == ["ordered_geometry_mismatch"]
    other["geometry_sha256"] = "a" * 64
    assert compare(args)["candidates"][1]["blockers"] == ["state_input_sha256_mismatch"]


@pytest.mark.parametrize("reader", [hydrogen, orca])
def test_default_and_explicit_last_segment_share_one_read_without_claiming_two_states(tmp_path, compare, reader):
    args = setup(tmp_path, reader)
    a, b = args["candidates"]
    b.update(multiplicity=1, source=dict(a["source"], segment_index=0))
    z = compare(args)
    assert z["pairs"][0]["reason"] == "same_result_reused"
    assert z["distinct_segments_read"] == 1
    if reader is orca:
        assert z["candidates"][0]["source"]["segment"]["selection"] == "last_job_only"
        assert z["candidates"][1]["source"]["segment"]["selection"] == "explicit"


@pytest.mark.parametrize("split", ["whole", "before_end", "after_end"])
def test_termination_bounds_spin_and_stability_across_scanner_chunks(split):
    from chem_compute_gaussian.toolkit import GaussianLogScanner

    scanner = GaussianLogScanner()
    job = hydrogen(extra=" The wavefunction has an internal instability.")
    trailer = " S**2 before annihilation 0.8, after 0.7\n The wavefunction is stable under the perturbations considered.\n"
    if split == "whole":
        scanner.consume(job + trailer)
    else:
        boundary = job.index(" Normal termination") if split == "before_end" else len(job)
        scanner.consume(job[:boundary])
        scanner.consume(job[boundary:] + trailer)
    parsed = scanner.result()
    assert parsed["wavefunction_stability"]["stable"] is False
    assert parsed["spin_diagnostics"]["s2_before"] == 0.0


@pytest.mark.parametrize(("first", "second", "blocker"), [
    (mulliken(-0.9, 0.9), mulliken(0.9, -0.9), "local_population_inconsistent"),
    (" S**2 before annihilation 0.8, after 0.0", " S**2 before annihilation 0.0, after 0.0",
     "conflicting_spin_diagnostics"),
], ids=["populations", "spin_squared"])
def test_same_scf_conflicting_spin_evidence_is_not_last_write_wins(tmp_path, compare, first, second, blocker):
    args = setup(tmp_path, hydrogen)
    path = tmp_path / "state0.log"
    sample = hydrogen(extra=second) if "Mulliken" in second else hydrogen()
    path.write_text(sample.replace(second, first + "\n" + second))
    row = compare(args)["candidates"][0]
    assert blocker in row["blockers"]
    assert row["source"]["energy_hartree"] == -1.1
    assert row["source"]["local_state"] == "unknown"
    repeat = second.replace("after 0.0", "after 0.00D+00")
    path.write_text(sample.replace(second, repeat + "\n" + second))
    assert compare(args)["comparable_pairs"] == 1
    path.write_text(sample.replace(" SCF Done:", " SCF Done: E(UHF) = -1.0\n" + first + "\n SCF Done:"))
    assert compare(args)["comparable_pairs"] == 1


def test_mixed_scf_methods_do_not_inherit_the_last_method(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    path = tmp_path / "state0.log"
    raw = hydrogen().replace(" SCF Done:", " SCF Done: E(UB3LYP) = -1.0\n SCF Done:")
    path.write_text(raw)
    result = compare(args)
    assert "scf_method_not_confirmed" in result["candidates"][0]["blockers"]
    assert "delta_e_hartree" not in result["pairs"][0]
    path.write_text(raw.replace("UB3LYP", "UHF"))
    assert compare(args)["comparable_pairs"] == 1
    earlier = hydrogen(extra=mulliken(-0.9, 0.9)).replace("UHF", "UB3LYP")
    path.write_text(earlier + "--Link1--\n" + hydrogen(extra=mulliken(0.9, -0.9)))
    assert compare(args)["comparable_pairs"] == 1
    args["candidates"][0]["source"]["segment_index"] = 0
    assert compare(args)["comparable_pairs"] == 0


def test_partial_local_sign_change_cannot_prove_global_reversal(tmp_path, compare):
    args = setup(tmp_path, hydrogen)
    args["local_spin_threshold"] = 0.1
    args["candidates"][0]["local_spins"] = [dict(atom=0, sign=1)]
    path = tmp_path / "state0.log"
    path.write_text(hydrogen(extra=mulliken(-0.9, 0.9)))
    row = compare(args)["candidates"][0]
    assert row["source"]["local_state"] == "unknown"
    assert "global_spin_reversal_unverified" in row["blockers"]
    args["candidates"][0]["local_spins"].append(dict(atom=1, sign=-1))
    assert compare(args)["candidates"][0]["source"]["local_state"] == "reversed_spin_axis"
    path.write_text(hydrogen(extra=mulliken(-0.9, 0.9)).replace("S**2", "missing"))
    row = compare(args)["candidates"][0]
    assert row["source"]["local_state"] == "unknown"
    assert "spin_evidence_or_tolerance_missing" in row["blockers"]


def test_orca_final_scf_diagnostics_must_agree_before_comparison(tmp_path, compare):
    args = setup(tmp_path, orca)
    source = tmp_path / "state0.log"
    table = """MULLIKEN ATOMIC CHARGES AND SPIN POPULATIONS
 0 H : 0.0  0.90
 1 H : 0.0 -0.90
Sum of atomic charges = 0.0"""
    stable = "The wavefunction is stable."
    unstable = "The wavefunction is unstable."
    spin = "Expectation value of <S**2> : "
    for extra, reason in (
        (spin + "2.0\n" + spin + "0.0", "conflicting_spin_diagnostics"),
        (table.replace("0.90", "0.01") + "\n" + table, "local_population_inconsistent"),
        (unstable, "wavefunction_unstable"),
        (unstable + "\n" + stable, "wavefunction_unstable"),
    ):
        source.write_text(orca(extra=extra))
        result = compare(args)
        first, second = result["candidates"]
        assert reason in first["blockers"]
        assert first["source"]["energy_hartree"] == -1.1
        assert first["source"]["local_state"] == "unknown"
        assert second["status"] == "verified" and second["source"]["wavefunction_stability"] is None
        assert "delta_e_hartree" not in result["pairs"][0]
        if extra == unstable:
            assert first["source"]["wavefunction_stability"] is False
    raw = orca(extra="\n".join([table, table, spin + "0.00D+00", stable]))
    source.write_text(raw.replace("*** SCF", unstable + "\n*** SCF"))
    result = compare(args)
    assert result["candidates"][0]["source"]["wavefunction_stability"] is True
    assert result["comparable_pairs"] == 1 and result["ground_state"] is None
