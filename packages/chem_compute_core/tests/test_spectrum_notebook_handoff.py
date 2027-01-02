import json

import pytest
from _mcp_router_helpers import load_mcp_module


def test_decimal_spectrum_grid_preserves_endpoint_and_spacing():
    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    params = {"peaks": [{"frequency": 0.3, "intensity": 9}], "step": 0.1, "x_max": 0.3}
    result = broaden(params)
    assert [row[0] for row in result["xy"]] == [0, 0.1, 0.2, 0.3]
    assert result["xy"][-1][1] == 9
    assert broaden(dict(params, x_max=0.299))["point_count"] == 3
    fine = broaden(dict(params, x_max=1e-6, step=1e-7))
    assert len(set(row[0] for row in fine["xy"])) == 11
    assert broaden(dict(params, x_min=1e16, x_max=1e16 + 2, step=1))["status"] == "BLOCK"


def test_preview_marks_missing_heights_and_centers_beyond_last_sample():
    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    params = dict(x_min=0, x_max=11, step=5, fwhm=1)
    peaks = [dict(frequency=0, intensity=0), dict(frequency=5), dict(frequency=11, intensity=2)]
    row = broaden(dict(params, peaks=peaks))
    assert row["status"] == "ok" and row["xy"][1][1] == pytest.approx(1)
    assert row["missing_intensity_unit_height_preview"]["first_indices_zero_based"] == [1]
    assert row["peak_center_outside_sampled_grid"]["first_indices_zero_based"] == [2]
    assert not broaden(dict(params, peaks=peaks[:1]))["warnings"]


@pytest.mark.parametrize("row", [[1], [1, 2, 3], [None, 1], ["x", 1], [1, float("nan")]])
def test_xy_rejects_incomplete_or_extra_values_before_writing(tmp_path, row):
    export = load_mcp_module("servers.spectroscopy").spectroscopy_export_xy
    path = tmp_path / "ir.csv"
    arguments = {"xy": [[1, 2], row], "output_path": str(path)}
    assert export(arguments)["status"] == "BLOCK"
    assert not path.exists()
    assert export(dict(arguments, xy=[[0.1, 2]]))["status"] == "ok"
    assert path.read_text() == "x,y\n0.1,2\n"


def test_clean_preserves_noncode_cells_and_source(tmp_path):
    module = load_mcp_module("servers.notebook_experiment")
    source, target = tmp_path / "example.ipynb", tmp_path / "clean.ipynb"
    cells = [
        {"cell_type": "markdown", "source": ["IR"], "metadata": {}},
        {"cell_type": "raw", "source": ["A"], "metadata": {}},
        {"cell_type": "code", "source": ["print(1)"], "outputs": [{}], "execution_count": 2},
    ]
    source.write_text(json.dumps({"nbformat": 4, "cells": cells}))
    result = module.notebook_clean_outputs({"input_path": str(source), "output_path": str(target)})
    assert result["cell_count"] == 3
    assert json.loads(source.read_text())["cells"] == cells
    assert json.loads(target.read_text())["cells"] == [
        *cells[:2], dict(cells[-1], outputs=[], execution_count=None)
    ]


def test_report_inventory_distinguishes_missing_and_nonfile(tmp_path):
    module = load_mcp_module("servers.report_render")
    file = tmp_path / "ir.csv"
    file.write_text("x,y\n1,2\n")
    missing = tmp_path / "absent.pdf"
    for index, paths in enumerate(([file, missing, tmp_path], [file], [])):
        output = tmp_path / f"report-{index}.json"
        result = module.report_render_bundle_manifest(
            {"output_path": str(output), "files": [str(p) for p in paths]}
        )
        inventory = json.loads(output.read_text())
        assert result["complete"] == inventory["complete"] == (index == 1)
        assert result["missing_files"] == [str(p.resolve()) for p in paths if p != file]


def test_notebook_executes_beside_reviewed_input_when_requested(tmp_path):
    nbf = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    module = load_mcp_module("servers.notebook_experiment")
    source, output = tmp_path / "input.ipynb", tmp_path / "stage" / "executed.ipynb"
    output.parent.mkdir()
    (tmp_path / "ir.csv").write_text("x,y\n1,2\n")
    nb = nbf.v4.new_notebook(cells=[nbf.v4.new_code_cell("print(open('ir.csv').read())")])
    nbf.write(nb, source)
    result = module.notebook_execute(
        {"input_path": str(source), "output_path": str(output), "use_notebook_directory": True}
    )
    assert result["status"] == "completed", result.get("stderr")
    assert "1,2" in nbf.read(output, as_version=4).cells[0].outputs[0].text
    assert not nbf.read(source, as_version=4).cells[0].outputs


def test_stretch_comparison_maps_rotated_isotopologue_and_does_not_match_by_order():
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    # Synthetic orthogonal bond stretches. Right frame is rotated 90 degrees,
    # atom order H(2), O, D(1); target vector also changes sign and scale.
    peaks = [
        dict(frequency=1500, displacement=[[0, 0, 0], [0, 1, 0], [1, 0, 0]]),
        dict(frequency=3500, displacement=[[0, -1, 0], [0, 0, 0], [0, 16, 0]]),
        dict(frequency=3700, displacement=[[-1, 0, 0], [16, 0, 0], [0, 0, 0]]),
    ]
    left = dict(elements=["O", "H", "H"], masses_u=[16, 1, 1],
                positions_angstrom=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    right = dict(elements=["H", "O", "H"], masses_u=[1, 16, 2],
                 positions_angstrom=[[0, 1, 0], [1, 1, 0], [1, 2, 0]], peaks=[
                     dict(frequency=1400, displacement=[[0, 1, 0], [0, 0, 0], [-1, 0, 0]]),
                     dict(frequency=2700, displacement=[[0, 0, 0], [0, 2, 0], [0, -16, 0]]),
                     dict(frequency=3500, displacement=[[-16, 0, 0], [1, 0, 0], [0, 0, 0]]),
                 ])
    spec = dict(left=left, right=right, atom_map=[1, 2, 0], bond=[0, 1])
    args = dict(peaks=peaks, step=100, stretch_comparison=spec)
    process = start_mcp_server("compute")
    try:
        initialize_mcp(process)
        reply = call_mcp_tool(process, "chem_compute_call_tool", dict(
            server="spectroscopy", tool="spectroscopy_broaden_ir", arguments=args), 2)
        assert reply["call_status"] == "ok", reply
        review = reply["result"]["stretch_review"]
        assert review["status"] == "candidate"
        assert review["left"]["index"] == 2 and review["right"]["index"] == 1
        assert review["delta_frequency_cm1"] == -1000
        assert review["absolute_cartesian_overlap"] > .99
        assert review["mass_changes"] == [dict(left_index=1, right_index=2, element="H",
                                               left_u=1, right_u=2)]
    finally:
        process.communicate(timeout=20)

    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    for change in (
        dict(atom_map=[1, 0, 2]), dict(atom_map=[1, 2, 2]),
        dict(left={k: v for k, v in left.items() if k != "masses_u"}),
        dict(right=dict(right, peaks=[dict(frequency=p["frequency"]) for p in right["peaks"]])),
        dict(right=dict(right, peaks=[right["peaks"][1]] * 3)),
    ):
        result = broaden(dict(args, stretch_comparison=dict(spec, **change)))
        assert result["xy"] and result["right_spectrum"]["xy"]
        assert result["stretch_review"]["status"] == "unassigned"
        assert "delta_frequency_cm1" not in result["stretch_review"]


def test_replay_ir_skill_pairs_dipoles_with_signed_modes(tmp_path, monkeypatch):
    import hashlib
    import runpy
    from pathlib import Path

    pytest.importorskip("pyscf")
    import numpy as np
    from pyscf import gto
    from pyscf.data.nist import BOHR
    from pyscf.hessian.thermo import harmonic_analysis

    skill = Path(__file__).resolve().parents[3] / ".codex/skills/chem-real-compute-orchestration"
    replay = runpy.run_path(str(skill / "scripts/ir_from_dipoles.py"))["replay"]
    monkeypatch.chdir(tmp_path)
    # Synthetic two-body spring, no electronic calculation.
    atoms = [["H", [0, 0, 0]], ["F", [0, 0, 1]]]
    mol = gto.M(atom=atoms, basis="sto-3g", verbose=0, parse_arg=False)
    h = np.zeros((2, 2, 3, 3))
    h[:, :, 2, 2] = [[1, -1], [-1, 1]]
    modes = harmonic_analysis(mol, h, mass=np.array([1., 19.]), imaginary_freq=False)
    model = dict(method="synthetic", basis="spring", charge=0, spin=0)
    freq = modes["freq_wavenumber"].tolist()
    log = dict(**model, initial=dict(atom=atoms), final_A=mol.atom_coords(unit="Angstrom").tolist(),
               frequencies_cm1=freq, converged=True, masses=[1, 19])
    Path("opt.log").write_text(json.dumps(log))
    np.save("h.npy", h)
    hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ("opt.log", "h.npy")}
    row = dict(mode_1based=1, wavenumber_cm1=freq[0], q=(-modes["norm_mode"][0]).tolist(),
               values=[dict(step_bohr_sqrt_u=t, plus_D=[0, 0, t*BOHR], minus_D=[0, 0, -t*BOHR])
                       for t in (.002, .001)])

    def check():
        data = json.dumps(dict(inputs=hashes, rows=[row])).encode()
        Path("ir.json").write_bytes(data)
        return replay(dict(log="opt.log", hessian="h.npy", dipoles="ir.json", model=model,
                           sha256={**hashes, "ir.json": hashlib.sha256(data).hexdigest()}))

    assert check()["lines"][0]["km_mol"] == pytest.approx(42.255)
    assert check()["peaks"] == [dict(frequency=freq[0], intensity=1)]
    row["values"].pop()
    with pytest.raises(ValueError, match="two distinct"):
        check()
    row["q"][0][2] += 1
    with pytest.raises(ValueError, match="identity"):
        check()
    Path("opt.log").write_text("different geometry")
    with pytest.raises(ValueError, match="digest mismatch"):
        check()


def test_selected_dipole_receipt_preserves_area_without_promoting_to_full_ir(tmp_path, monkeypatch):
    import hashlib
    import runpy
    from pathlib import Path

    pytest.importorskip("pyscf")
    import numpy as np
    from pyscf import gto
    from pyscf.data.nist import BOHR
    from pyscf.hessian.thermo import harmonic_analysis

    skill = Path(__file__).resolve().parents[3] / ".codex/skills/chem-real-compute-orchestration"
    script = runpy.run_path(str(skill / "scripts/ir_from_dipoles.py"))
    replay = script["replay"]
    broaden = load_mcp_module("servers.spectroscopy").spectroscopy_broaden_ir
    monkeypatch.chdir(tmp_path)
    # Synthetic positive Hessian, three projected vibrations and only one dipole record.
    atoms = [["O", [0, 0, 0]], ["H", [1, 0, 0]], ["H", [0, .97, 0]]]
    state = dict(atom=atoms, charge=0, spin=0, unit="Angstrom")
    model = dict(method="synthetic", basis="spring", charge=0, spin=0)
    mol = gto.M(atom=atoms, basis="sto-3g", verbose=0, parse_arg=False)
    h = np.diag(np.arange(1., 10.) / 10).reshape(3, 3, 3, 3).transpose(0, 2, 1, 3)
    modes = harmonic_analysis(mol, h, mass=np.array([16., 1., 1.]), imaginary_freq=False)
    freq = modes["freq_wavenumber"].tolist()
    Path("r.json").write_text(json.dumps(dict(method="synthetic", basis="spring", converged=True,
        initial=state, final=state, frequencies_cm1=freq, masses=[16, 1, 1])))
    np.save("h.npy", h)
    np.save("q.npy", modes["norm_mode"])
    pins = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ("r.json", "q.npy")}
    receipt = dict(inputs=pins, mode_1based=2, wavenumber_cm1=freq[1], q=modes["norm_mode"][1].tolist(),
                   values=[dict(step_bohr_sqrt_u=t, plus_D=[0, t*BOHR, 0], minus_D=[0, -t*BOHR, 0],
                                km_mol=999) for t in (.001, .002)])

    def review(width):
        Path("d.json").write_text(json.dumps(receipt))
        digests = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (*pins, "h.npy", "d.json")}
        return replay(dict(log="r.json", hessian="h.npy", dipoles="d.json", directions="q.npy",
                           model=model, sha256=digests, fwhm=width))

    for width in (10, 20):
        result = review(width)
        assert result["scope"] == "selected_mode_only" and result["total_modes"] == 3
        assert not result["normalized"] and not result["population_weighted"]
        line, = result["lines"]
        assert line["mode_1based"] == 2 and line["km_mol"] == pytest.approx(42.255)
        spectrum = broaden(dict(result["broaden_arguments"], x_min=freq[1]-80, x_max=freq[1]+80, step=.25))
        x, y = np.array(spectrum["xy"]).T
        assert np.trapezoid(y, x) == pytest.approx(line["km_mol"])
    plan = dict(log="r.json", hessian="h.npy", directions="q.npy", model=model,
                sha256={**pins, "h.npy": hashlib.sha256(Path("h.npy").read_bytes()).hexdigest()},
                plan_dipoles=dict(bond=[0, 1], steps_bohr_sqrt_u=[.001, .002]))
    # Reusing the Hessian changes only one nuclear mass; no dipole or empirical factor.
    iso = dict(bond=[0, 1], atom_index=1, target_mass_u=2.014, unconstrained=True)
    sources = {key: val for key, val in plan.items() if key != "plan_dipoles"}
    shifted = replay(dict(sources, isotope_stretch=iso))
    assert shifted["scope"] == "fixed_hessian_position_only" and "peaks" not in shifted
    assert shifted["original_masses_u"] == [16, 1, 1] and shifted["target_masses_u"] == [16, 2.014, 1]
    assert shifted["delta_frequency_cm1"] < 0 and not shifted["isotope_intensities_available"]
    # Project-relative paths stay pinned even when another branch has the same basenames.
    branch = Path("归档/分支 A")
    branch.mkdir(parents=True)
    nested = dict(sources, isotope_stretch=iso, sha256={})
    for key in ("log", "hessian", "directions"):
        name = sources[key]
        (branch/name).write_bytes(Path(name).read_bytes())
        nested[key] = (branch/name).as_posix()
        nested["sha256"][nested[key]] = sources["sha256"][name]
    with monkeypatch.context() as ctx:
        ctx.setenv("CHEM_COMPUTE_PROJECT_ROOT", str(tmp_path))
        ctx.setenv("CHEM_COMPUTE_EVIDENCE_ROOT", str(tmp_path.parent / (tmp_path.name+"-evidence")))
        assert replay(nested)["right"] == shifted["right"]
        (branch/"q.npy").write_bytes(b"changed")
        with pytest.raises(ValueError, match="source digest mismatch"):
            replay(nested)
        (branch/"q.npy").unlink()
        (branch/"q.npy").symlink_to(tmp_path/"q.npy")
        with pytest.raises(ValueError):
            replay(nested)
        branch.rename(branch.parent/"other")
        branch.symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ValueError):
            replay(nested)
        with pytest.raises(ValueError, match="project-relative"):
            replay(dict(nested, log="../r.json"))
    close = modes["freq_wavenumber"].copy()
    close[1] = close[0] + .5
    with pytest.raises(ValueError, match="near-degenerate"):
        script["isotope_stretch"](iso, mol, h, state, np.array([16., 1., 1.]),
                                  dict(modes, freq_wavenumber=close), modes["norm_mode"])
    for change in (dict(atom_index=2), dict(target_mass_u=1.), dict(unconstrained=False)):
        with pytest.raises(ValueError):
            replay(dict(sources, isotope_stretch={**iso, **change}))
    with pytest.raises(ValueError, match="excludes dipole or scaling"):
        replay(dict(plan, isotope_stretch=iso))
    preview = replay(plan)
    assert not preview["executed"] and len(preview["missing"]) == 4
    template = preview["receipt_template"]
    assert template["mode_1based"] == 1
    for task in preview["missing"]:
        xyz = np.array([atom[1] for atom in task["geometry"]["atom"]])
        assert task["geometry"]["unit"] == "Bohr"
        np.testing.assert_allclose(xyz, mol.atom_coords() + task["signed_step_bohr_sqrt_u"]*modes["norm_mode"][0])
    # A reviewed vibration is not a claim about a single bond.
    mode = dict(mode_1based=2, wavenumber_cm1=freq[1], log_sha256=pins["r.json"])
    requested = dict(mode=mode, steps_bohr_sqrt_u=[.001, .002])
    explicit = replay(dict(plan, plan_dipoles=requested))
    assert not explicit["bond_assigned"] and "bond" not in explicit["receipt_template"]
    assert not explicit["executed"] and len(explicit["missing"]) == 4
    np.testing.assert_allclose(explicit["receipt_template"]["q"], modes["norm_mode"][1])
    for conflict in (dict(mode_1based=1), dict(mode_1based=0), dict(log_sha256=pins["q.npy"]),
                     dict(wavenumber_cm1=freq[1]*.95)):
        with pytest.raises(ValueError):
            replay(dict(plan, plan_dipoles=dict(requested, mode={**mode, **conflict})))
    with pytest.raises(ValueError, match="not both"):
        replay(dict(plan, plan_dipoles=dict(requested, bond=[0, 1])))
    template["values"][1]["minus_D"] = [0, 0, 0]  # zero dipole is not a missing value
    Path("partial.json").write_text(json.dumps(template))
    plan["sha256"]["partial.json"] = hashlib.sha256(Path("partial.json").read_bytes()).hexdigest()
    assert replay(dict(plan, dipoles="partial.json"))["missing"] == preview["missing"][:-1]
    plan["sha256"]["d.json"] = hashlib.sha256(Path("d.json").read_bytes()).hexdigest()
    options = dict(inventory=["d.json", "partial.json"], steps_bohr_sqrt_u=[.001, .002])
    Path("freq.log").write_text("test source")
    plan["sha256"]["freq.log"] = hashlib.sha256(Path("freq.log").read_bytes()).hexdigest()
    plan["frequency_source"] = dict(path="freq.log", fragment=state, raw_cm1=np.round(freq, 4).tolist())
    partial = replay({**{k: v for k, v in plan.items() if k != "directions"}, "plan_dipoles": options})
    assert partial["missing_single_points"] is None and partial["missing_sources"] == ["directions"]
    with pytest.raises(ValueError, match="frequency source geometry"):
        replay(dict(plan, plan_dipoles=options, frequency_source=dict(plan["frequency_source"], raw_cm1=freq[::-1])))
    audit = replay(dict(plan, plan_dipoles=options))
    assert audit["missing_single_points"] == 7 and not audit["executed"] and not audit["intensities_verified"]
    assert [r["dipoles"] for r in audit["modes"]] == ["partial.json", "d.json", None]
    assert [r["missing_signed_steps_bohr_sqrt_u"] for r in audit["modes"]] == [
        [.001, -.001, .002], [], [.001, -.001, .002, -.002],
    ]
    def search(low, high):
        return replay(dict(plan, plan_dipoles=dict(options, window_cm1=[low, high])))

    mixed = search(freq[0]-.1, freq[1]+.1)
    assert mixed["missing_single_points"] is None and "missing" not in mixed
    assert [c["mode_1based"] for c in mixed["candidates"]] == [1, 2]
    assert search(freq[2]+1, freq[2]+2)["reason"] == "no_mode_in_window"
    selected = search(freq[0]-.1, freq[0]+.1)
    assert selected["missing_single_points"] == 3 and selected["missing"] == preview["missing"][:-1]
    complete = search(freq[1]-.1, freq[1]+.1)
    assert complete["dipoles"] == "d.json" and complete["missing_single_points"] == 0
    assert not complete["intensities_verified"] and not complete["executed"]
    assert all("replay_request" not in item for item in (audit, mixed, selected, partial))
    request = complete["replay_request"]
    assert "plan_dipoles" not in request and request["dipoles"] == "d.json"
    assert set(request["sha256"]) == {"d.json", "freq.log", "r.json", "h.npy", "q.npy"}
    line = replay(request)
    assert line["area_unit"] == "km/mol" and "broaden_arguments" not in line
    assert line["lines"][0]["km_mol"] == pytest.approx(42.255)
    assert replay(dict(request, fwhm=20))["lines"] == line["lines"]
    # The plan checks coverage, not derivative stability. Recheck all pins on replay.
    altered = json.loads(Path("d.json").read_text())
    altered["values"][1]["plus_D"][1] *= 2
    Path("d.json").write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="source digest"):
        replay(request)
    with pytest.raises(ValueError, match="step-sensitive"):
        replay(dict(request, sha256={**request["sha256"], "d.json": hashlib.sha256(Path("d.json").read_bytes()).hexdigest()}))
    Path("d.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="one reviewed receipt"):
        replay(dict(plan, plan_dipoles=dict(options, inventory=["d.json", "d.json"])))
    with pytest.raises(ValueError, match="source digest"):
        replay(dict(plan, plan_dipoles=options, sha256={**plan["sha256"], "d.json": "0"*64}))
    plan["plan_dipoles"]["bond"] = [0, 2]
    with pytest.raises(ValueError, match="dipole mode mismatch"):
        replay(dict(plan, dipoles="partial.json"))
    receipt["mode_1based"] = 1
    with pytest.raises(ValueError, match="direction mismatch"):
        review(20)
    receipt["inputs"] = {}
    with pytest.raises(ValueError, match="unlinked dipoles"):
        review(20)


def test_experimental_ir_csv_retains_overlapping_candidates_and_raw_positions(tmp_path):
    import hashlib
    import itertools

    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    # Synthetic descending absorbance trace; not an experimental attribution.
    root = tmp_path / "project"
    root.mkdir()
    source = root / "simulated.csv"
    source.write_text("wavenumber_cm1,absorbance\n120,0\n110,1\n100,0\n90,2\n80,0\n")
    ids = itertools.count(2)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence"),
    }) as proc:
        initialize_mcp(proc)

        def discover(question):
            return call_mcp_tool(proc, "chem_compute_list_tools",
                                 dict(query=question, detail="index"), next(ids))["tools"]

        overlay = discover("有一份红外测量表和两支计算峰,叠画在一起看是否吻合")[0]
        assert overlay["name"] == "spectroscopy_compare_experiment"
        assert all(key in overlay["description"] for key in ("overlay=true", "experimental_csv", "computed_ir_files"))
        assert discover("红外实验表和计算峰怎么对比?")[0]["name"] == overlay["name"]
        assert discover("SMILES: CCO 怎么获得红外峰?")[0]["name"] == "chem_compute_research_orchestrate"
        assert not discover("室温下怎么修红外遥控器?")
        assert discover("有没有比 OH 伸缩更合适的识别峰?")[0]["name"] == "spectroscopy_broaden_ir"

        isotope = discover("假如只把乙醇羟基那个H换成D,之前的计算够不够?")[0]
        assert isotope["name"] == "spectroscopy_broaden_ir"
        assert all(term in isotope["description"] for term in ("isotope_stretch", "Hessian", "同一几何"))

        mixed = "已有 PySCF Hessian\uff0cO-H 换成 O-D 后会移多少\uff1f"
        assert discover(mixed)[0]["name"] == isotope["name"]
        assert "同模型同介质" in discover("用 PySCF Hessian 看 O\u2013H → O\u2013D 峰移多少?")[0]["description"]
        for extra in ("unknown_parameter", "B3LYP 水溶液"):
            assert not discover(mixed.replace("后会", extra + "后会"))
        assert not discover(mixed.replace("O-D", "C-D"))

        def compare(**overrides):
            args = dict(project_root=str(root), experimental_csv=source.name, tolerance=2)
            if "experimental_pair" in overrides:
                del args["experimental_csv"]
            if "computed_ir_files" not in overrides:
                args["computed_peaks"] = [dict(frequency=121), dict(frequency=123)]
            response = call_mcp_tool(proc, "chem_compute_call_tool", dict(
                server=overlay["server"], tool=overlay["name"],
                arguments={**args, **overrides}), next(ids))
            assert response["call_status"] == "ok"
            return response["result"]

        raw = compare()
        assert raw["status"] == "ok" and not any(row["matched"] for row in raw["matches"]), raw
        review = compare(frequency_scale=.9)
        assert review["trace"]["csv_lines"] == [3, 5]
        assert review["trace"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
        assert review["computed_positions"][0] == dict(raw=121, scaled=pytest.approx(108.9))
        assert [row["candidate_indices"] for row in review["matches"]] == [[0, 1], []]
        assert "multiple_computed_candidates_within_tolerance" in review["warnings"]
        assert not review["population_inferred"]
        assert "computed_candidate_shared_by_experimental_peaks" in compare(tolerance=40)["warnings"]
        # Project files from the selected-mode Skill; XY maxima are not raw sticks.
        import math

        names = ["left.json", "right.json"]
        for path, mode, freq in zip(names, [2, 3], [121, 123], strict=True):
            entry = dict(scope="selected_mode_only", total_modes=3, normalized=False, population_weighted=False,
                         area_unit="km/mol", model=dict(method="RHF", basis="test", charge=0, spin=0),
                         sha256={f"input{i}": str(i)*64 for i in range(4)},
                         lines=[dict(mode_1based=mode, frequency=freq, km_mol=4)],
                         broaden_arguments=dict(fwhm=4, peaks=[dict(frequency=freq,
                             intensity=math.sqrt(4 * math.log(2) / math.pi))]))
            (root/path).write_text(json.dumps(entry if mode == 2 else dict(replay=entry, xy=[[90, 1]])))
        # The same single line is not evidence of ensemble coverage.
        goal = "三个候选都算完了吗,这个红外谱能代表整体吗,还需要补算什么?"
        vague = "给的3个候选都算完了吗,能不能把这个谱当所有分子的?还要补哪份?"
        for query in (goal, vague):
            assert discover(query)[0]["name"] == "chem_compute_research_orchestrate"
        assert discover("金属表面的吸附能缺值要怎么补算?")[0]["name"] == "ml_train_evaluate_predictions"
        assert not discover(vague + " unknown_model")
        (root/"seeds.xyz").write_text("2\n\nH 0 0 0\nH 0 0 .74\n")
        (root/"wrong.json").write_text("{}")

        def coverage(question):
            response = call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(root), research_question=question, execute=True,
                available_resources=dict(local_outputs=dict(
                    single=names[0], source="seeds.xyz", optimized="wrong.json"))), next(ids))
            assert not response["side_effects_executed"]
            return response.get("analysis_handoff", {})

        for query in (goal, vague):
            audit = coverage(query)
            assert audit["completed_candidates"] is None and not audit["population_inferred"]
            assert not audit["full_spectrum"]
            assert audit["missing"] == ["optimized_digest_mismatch", "directions", "hessian"]
            template = audit["candidate_template"]["arguments"]
            assert template["source_path"] == "seeds.xyz" and template["parameters"] == {"review_only": True}
        assert not coverage("机器学习模型的候选预测都算完了吗,这个红外谱能代表整体吗?")
        assert not coverage(goal.replace("红外", "拉曼"))

        files = dict(computed_ir_files=names, frequency_scale=.9)
        result = compare(**files)
        assert result["overlapping_indices"] == [[0, 1]]
        assert result["matches"] == review["matches"]
        assert [p["mode_1based"] for p in result["computed_positions"]] == [2, 3]
        assert result["computed_positions"][0]["sha256"] == hashlib.sha256((root/names[0]).read_bytes()).hexdigest()
        assert "selected_modes_only_not_full_spectra" in result["warnings"]
        assert "overlay_document" not in result
        doc = compare(**files, overlay=True)["overlay_document"]
        assert doc["style"]["frame"] == "full" and doc["x_axis"]["reverse"]
        assert doc["style"]["tick_font"]["family"] == "DejaVu Sans"
        trace, first, second = doc["datasets"]
        assert [p["y"] for p in trace["points"]] == [0, .5, 0, 1, 0]
        assert trace["source"]["source_sha256"] == review["trace"]["sha256"]
        for dataset, position in zip([first, second], result["computed_positions"], strict=True):
            assert dataset["source"]["source_sha256"] == position["sha256"]
            assert dataset["source"]["spectrum_parameters"]["raw"] == position["raw"]
            assert dataset["points"][80]["x"] == position["scaled"]
            assert dataset["points"][90]["y"] == pytest.approx(.5)
        def broaden(**kw):
            args = dict(project_root=str(root), computed_ir_files=names, x_min=85, x_max=155, step=.25)
            return call_mcp_tool(proc, "chem_compute_call_tool", dict(
                server="spectroscopy", tool="spectroscopy_broaden_ir", arguments={**args, **kw}),
                next(ids))["result"]

        def identify(question, table=source.name):
            return call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(root), research_question=question,
                available_resources=dict(local_outputs={"a": names[0], "b": table})), next(ids))

        question = "110 附近的峰能证明是这种分子吗?"
        assert "analysis_handoff" not in identify(question, names[1])
        assert "analysis_handoff" not in identify("110 附近的拉曼峰能证明是这种分子吗?")
        plan = identify(question)
        handoff = plan["analysis_handoff"]
        assert not plan["side_effects_executed"] and not handoff["comparison_performed"]
        assert not handoff["identity_confirmed"] and handoff["instrument_resolution_cm1"] is None
        template = handoff["comparison_template"]
        assert template["tool"] == overlay["name"] and template["server"] == overlay["server"]
        unnumbered = "我想拿这次理论谱和手里的实验红外比较,哪一支能认?"
        candidate = identify(unnumbered)["analysis_handoff"]
        assert candidate["comparison_template"] == template and not candidate["identity_confirmed"]
        assert "analysis_handoff" not in identify(unnumbered.replace("红外", "拉曼"))
        assert "analysis_handoff" not in identify(unnumbered + "频率已缩放")
        check = compare(**template["arguments"])
        assert check["trace"] == handoff["independent_sources"]["trace"]
        assert check["computed_positions"][0]["sha256"] == handoff["independent_sources"]["theory"]["sha256"]
        assert [m["experimental"] for m in check["matches"]] == [110, 90]
        assert check["frequency_scale"] == 1 and check["tolerance"] == 25
        assert "computed_candidate_shared_by_experimental_peaks" in compare(
            **{**template["arguments"], "tolerance": 32})["warnings"]

        question_phase = "我有旧的气相乙醇振动结果,想对照一条溶液红外谱判断是不是同一构象"
        phase = identify(question_phase)["analysis_handoff"]
        assert phase["comparison_template"] == template
        assert not phase["identity_confirmed"] and not phase["medium_verified"]
        assert "氢键" in phase["next_action"] and "独立指纹带" in phase["next_action"]
        assert "analysis_handoff" not in identify(question_phase.replace("红外", "拉曼"))
        assert "analysis_handoff" not in identify(question_phase + ",峰位已缩放")
        sources = dict(trace=source.name, x=names[0], y=names[1])
        pair = call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
            project_root=str(root), research_question=question_phase,
            available_resources=dict(local_outputs=sources)), next(ids))["analysis_handoff"]
        assert not pair["comparison_performed"] and not pair["population_inferred"]
        screened = compare(**pair["comparison_template"]["arguments"])
        assert [p["sha256"] for p in screened["computed_positions"]] == [
            p["sha256"] for p in pair["independent_sources"]["theories"]]
        assert screened["matches"][0]["candidate_indices"] == [0, 1]
        assert "display_fwhm_windows_overlap" in screened["warnings"]

        def fingerprint(question):
            return call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(root), research_question=question,
                available_resources=dict(local_outputs=sources)), next(ids))

        bands = fingerprint("能不能用其他指纹区分辨构象?")["analysis_handoff"]
        assert not bands["identity_confirmed"] and not bands["population_inferred"]
        assert "重复导出" in bands["next_action"] and "独立模式" in bands["next_action"]
        assert compare(**bands["comparison_template"]["arguments"])["matches"] == screened["matches"]
        assert "analysis_handoff" not in fingerprint("用分子指纹区分构象?")
        assert "analysis_handoff" not in fingerprint("能用拉曼指纹带区分构象吗?")

        adjacent = identify("这两个相邻峰是不是来自同一个振动?")["analysis_handoff"]
        assert not adjacent["identity_confirmed"] and "不能重复计证" in adjacent["next_action"]
        args = dict(adjacent["comparison_template"]["arguments"], project_root=str(root), tolerance=32, overlay=True)
        summary = call_mcp_tool(proc, "chem_compute_call_tool", dict(
            server=template["server"], tool=template["tool"], arguments=args,
            fields=["matches", "tolerance", "frequency_scale"]), next(ids))["result"]
        assert "overlay_document" not in summary
        assert [m["candidate_indices"] for m in summary["matches"]] == [[0], [0]]
        assert "computed_candidate_shared_by_experimental_peaks" in summary["warnings"]
        assert "analysis_handoff" not in identify("相邻峰是否来自同一个拉曼振动?")

        def redraw(center):
            return call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(root), research_question=f"{center}附近那一峰的科研图能否直接重画?",
                available_resources=dict(local_outputs={"receipt": names[0]})), next(ids))

        assert "analysis_handoff" not in redraw(123)
        plan = redraw(121)
        single = plan["analysis_handoff"]["broadening_template"]["arguments"]
        assert "fwhm" not in single and not plan["side_effects_executed"]
        panel = broaden(**single)["overlay_document"]
        series, = panel["datasets"]
        assert "1 selected mode" in panel["title"] and "Computed IR only" in panel["title"]
        assert series["source"]["source_sha256"] == single["expected_sha256"]
        params = series["source"]["spectrum_parameters"]
        assert params["fwhm_cm1"] == params["archived_fwhm_cm1"] == 4
        assert not params["experimental_data_included"] and not params["population_weighted"]
        assert broaden(**single, equal_amounts_preview=True)["status"] == "BLOCK"
        original = (root/names[0]).read_bytes()
        line = json.loads(original)
        del line["broaden_arguments"]
        line["sha256"]["freq.log"] = "a" * 64
        (root/names[0]).write_text(json.dumps(line))
        assert broaden(**single)["blockers"] == ["selected_ir_receipt_changed"]
        bare = redraw(121)["analysis_handoff"]["broadening_template"]["arguments"]
        assert broaden(**bare)["blockers"] == ["explicit_display_fwhm_required"]
        explicit = broaden(**bare, fwhm=5)
        assert explicit["spectra"][0]["archived_fwhm_cm1"] is None
        assert explicit["spectra"][0]["sampled_area_km_mol"] == pytest.approx(4)
        (root/names[0]).write_bytes(original)
        base = broaden(fwhm=4)
        assert not base["normalized"] and not base["population_inferred"] and "equal_amounts_preview" not in base
        wide = broaden(fwhm=8, equal_amounts_preview=True, overlay=True)
        panel = wide["overlay_document"]
        assert panel["style"]["frame"] == "full" and panel["x_axis"]["reverse"]
        assert "Computed IR only" in panel["title"] and "selected modes" in panel["title"] and "unscaled" in panel["title"]
        assert panel["style"]["tick_font"]["family"] == "DejaVu Sans"
        assert "cm⁻¹" in panel["title"] and panel["x_axis"]["unit"] == "cm^-1"
        assert all("cm⁻¹" in d["label"] and d["x_unit"] == "cm^-1" for d in panel["datasets"])
        for series, curve in zip(panel["datasets"], wide["spectra"], strict=True):
            params = series["source"]["spectrum_parameters"]
            assert series["source"]["source_sha256"] == curve["sha256"]
            assert params["scope"] == "selected_mode_only" and not params["experimental_data_included"]
            assert params["frequency_scale"] == 1 and not params["normalized"] and not params["population_weighted"]
            assert params["fwhm_cm1"] == 8 and params["km_mol"] == curve["km_mol"]
            assert [[p["x"], p["y"]] for p in series["points"]] == curve["xy"]
        assert wide["equal_amounts_preview"]["strict_maxima_cm1"] == [122]
        for before, after in zip(base["spectra"], wide["spectra"], strict=True):
            assert after["sampled_area_km_mol"] == pytest.approx(before["km_mol"])
            assert after["peak_height"] == pytest.approx(before["peak_height"]/2)
            assert after["archived_fwhm_cm1"] == 4 and after["fwhm_cm1"] == 8
            assert after["raw"] == after["scaled"] == before["raw"]
        assert broaden(fwhm=8, peaks=[])["status"] == "BLOCK"
        clipped = broaden(fwhm=8, x_max=121, equal_amounts_preview=True, overlay=True)
        assert "overlay_document" not in clipped
        assert "equal_amounts_preview" not in clipped
        assert "check_window_and_sampling_before_counting_maxima" in clipped["warnings"]
        # Same grid in opposite orders. Only the sampled maximum changes.
        assert "experimental_pair" in discover("两张红外测量表和两支计算峰,峰位移动还有其他解释吗?")[0]["description"]
        a, b = root/"a.csv", root/"b.csv"
        pair = [dict(path=a.name, condition="t0"), dict(path=b.name, condition="t1")]
        header = "wavenumber_cm1,absorbance\n"
        a.write_text(header + "108,0\n109,2\n109.8,1\n110,0\n111,0\n")
        b.write_text(header + "111,0\n110,2\n109.8,1\n109,0\n108,0\n")
        joined = compare(**files, experimental_pair=pair)
        assert joined["computed_positions"] == result["computed_positions"]
        assert joined["overlapping_indices"] == [[0, 1]]
        assert [r["condition"] for r in joined["traces"]] == ["t0", "t1"]
        assert [r["sha256"] for r in joined["traces"]] == [hashlib.sha256(p.read_bytes()).hexdigest() for p in (a,b)]
        shift = joined["pair_review"]
        assert shift["apparent_shift_cm1"] == 1 and shift["shared_candidate_indices"] == [0, 1]
        assert shift["nearest_candidate_switched"] and not shift["unique_assignment"]
        assert not shift["normalized"] and not joined["population_inferred"]
        assert compare(**files, experimental_pair=pair[::-1])["pair_review"]["apparent_shift_cm1"] == -1
        assert compare(**files, experimental_pair=pair, overlay=True)["status"] == "BLOCK"
        b.write_text(header + "111,0\n110,1\n109.8,2\n109,0\n108,0\n")
        tied = compare(**files, experimental_pair=pair)["pair_review"]
        assert tied["nearest_indices"] == [0, None] and tied["nearest_candidate_switched"] is None
        for content, error in (
            (a.read_text(), "duplicate_ir_trace_check_condition_sources"),
            (source.read_text(), "isolate_one_strict_extremum_per_condition"),
            (header + "108,0\n110,2\n111,0\n", "check_common_ir_grid_and_signal"),
        ):
            b.write_text(content)
            assert compare(**files, experimental_pair=pair)["blockers"] == [error]
        # No second scale, area weighting by file count, or silent conversion from transmission.
        source.write_text("wavenumber_cm1,transmittance\n120,80\n110,20\n100,80\n")
        trans = compare(**files, overlay=True)
        assert "overlay_document" not in trans and trans["matches"][0]["matched"]
        assert "overlay_requires_absorbance_not_transmittance" in trans["warnings"]
        assert "transmittance_scale_unspecified_positions_only" in trans["warnings"]

        def convert(unit):
            return compare(**files, overlay=True, transmittance_to_absorbance=unit)

        percent = convert("percent")
        assert percent["matches"] == trans["matches"]
        assert percent["trace"]["csv_lines"] == [3]
        assert percent["trace"]["extrema"] == "minima"
        measured, *theory = percent["overlay_document"]["datasets"]
        assert theory == [first, second]
        params = measured["source"]["spectrum_parameters"]
        assert params["raw_transmittance"] == [80, 20, 80] and params["transmittance_unit"] == "percent"
        assert not params["baseline_corrected"] and params["divisor"] == pytest.approx(-math.log10(.2))
        assert measured["points"][0]["y"] == pytest.approx(math.log10(.8) / math.log10(.2))
        assert measured["points"][1] == {"x": 110, "y": 1}
        assert "overlay_document" not in convert("fraction")
        source.write_text("wavenumber_cm1,transmittance\n100,.8\n110,.2\n120,.8\n")
        fraction = convert("fraction")
        assert fraction["overlay_document"]["datasets"][0]["points"] == measured["points"][::-1]
        assert fraction["matches"] == trans["matches"]
        for bad in ("0", "-0.2", "1.01"):
            source.write_text(f"wavenumber_cm1,transmittance\n100,.8\n110,{bad}\n120,.8\n")
            invalid = convert("fraction")
            assert "overlay_document" not in invalid and not invalid["matches"]
            if bad != "1.01":
                assert invalid["trace"]["excluded_valley_lines"] == [3]
            assert "check_transmittance_scale_saturation_and_baseline" in invalid["warnings"]
        source.write_text("wavenumber_cm1,transmittance\n100,.8\n110,.2\n111,.2\n120,.8\n")
        plateau = convert("fraction")
        assert not plateau["matches"] and "no_strict_interior_peaks" in plateau["warnings"]
        source.write_text("wavenumber_cm1,absorbance\n100,.2\n110,.8\n120,.2\n")
        assert convert("fraction")["status"] == "BLOCK"
        assert compare(**files, computed_peaks=[])["status"] == "BLOCK"
        for invalid in (dict(frequency_scale=.9), dict(area_unit="arb."), dict(normalized=True)):
            (root/names[1]).write_text(json.dumps({**entry, **invalid}))
            assert compare(**files)["invalid_computed_index"] == 1
        # Different container bytes cannot manufacture a second mode. Conversely
        # equal mode numbers from independent calculations are not duplicates.
        replay = json.loads((root/names[0]).read_bytes())
        (root/names[1]).write_text(json.dumps(dict(replay=replay, xy=[]), indent=2))
        assert compare(**files)["blockers"] == ["duplicate_ir_receipt"]
        replay["sha256"]["input0"] = "a"*64
        (root/names[1]).write_text(json.dumps(replay))
        assert compare(**files)["status"] == "ok"
        (root/names[1]).write_bytes((root/names[0]).read_bytes())
        assert compare(**files)["blockers"] == ["duplicate_ir_receipt"]
        source.write_text("wavenumber_cm1,transmittance\n120,80\n121,20\n122,80\n")
        assert compare(tolerance=0)["matches"][0]["candidate_indices"] == [0]
        for bad in (dict(experimental_peaks=[121]), dict(experimental_csv="../simulated.csv"),
                    dict(computed_peaks=[dict(frequency=-1)])):
            assert compare(**bad)["status"] == "BLOCK"
        for trace in ("nm,absorbance\n1,0\n2,1\n3,0", "wavenumber_cm1,absorbance\n1,0\n2,1\n1,0"):
            source.write_text(trace)
            assert compare()["status"] == "BLOCK"


def test_isotope_question_hands_off_only_supplied_mode_sources(tmp_path):
    import itertools

    import numpy as np
    from _mcp_test_helpers import call_mcp_tool, initialize_mcp, start_mcp_server

    pytest.importorskip("rdkit")
    # Synthetic hydroxide inventory. A plan does not certify the Hessian or run the Skill.
    root = tmp_path / "project"
    root.mkdir()
    state = dict(atom=[["O", [0., 0., 0.]], ["H", [.97, 0., 0.]]], unit="Angstrom", charge=-1, spin=0)
    record = dict(method="synthetic", basis="spring", converged=True, initial=state, final=state,
                  masses=[16., 1.], frequencies_cm1=[3500.])
    (root/"r.json").write_text(json.dumps(record))
    np.save(root/"h.npy", np.zeros((2, 2, 3, 3)))
    np.save(root/"q.npy", np.array([[[-.0625, 0., 0.], [1., 0., 0.]]]))
    files = dict(optimized="r.json", hessian="h.npy", directions="q.npy")
    mixed = "已有 PySCF Hessian,O-H 换成 O-D 后会移多少?"
    ids = itertools.count(2)
    with start_mcp_server("compute", env_overrides={
        "CHEM_COMPUTE_PROJECT_ROOT": str(root), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path/"evidence"),
    }) as proc:
        initialize_mcp(proc)

        def ask(goal, outputs=files):
            result = call_mcp_tool(proc, "chem_compute_research_orchestrate", dict(
                project_root=str(root), research_question=goal, execute=True,
                available_resources=dict(local_outputs=outputs)), next(ids))
            assert not result["side_effects_executed"] and not result["plan"]["steps"]
            return result.get("analysis_handoff", {})

        # All hashes are genuine, but the two NPY inputs or the JSON logs
        # can still be assigned to the wrong roles.
        import hashlib

        (root/"dipole.json").write_text('{"values":[]}')
        hashes = {k: hashlib.sha256((root/k).read_bytes()).hexdigest()
                  for k in [*files.values(), "dipole.json"]}
        (root/"one.json").write_text(json.dumps(dict(
            scope="selected_mode_only", area_unit="km/mol", total_modes=1, normalized=False,
            population_weighted=False, sha256=hashes,
            model=dict(method="synthetic", basis="spring", charge=-1, spin=0),
            lines=[dict(mode_1based=1, frequency=3500., km_mol=1.)])))
        goal = "三个候选都算完了吗,这个红外谱能代表整体吗?"
        named = dict(files, single="one.json")
        assert ask(goal, named)["missing"] == ["source"]
        wrong = ask(goal, dict(named, directions="h.npy", hessian="q.npy"))
        assert wrong["missing"] == ["source", "directions_role_mismatch", "hessian_role_mismatch"]
        assert ask(goal, dict(named, optimized="dipole.json"))["missing"] == [
            "source", "optimized_role_mismatch"]

        # Same graph, three starts plus a copy. Preserve the source frame
        # numbers, even if the selected mode belongs to a non-first start.
        frame = "2\n\nO 0 0 0\nH .97 0 0\n"
        (root/"starts.xyz").write_text(frame.replace(".97", ".93") + frame*2 + frame.replace(".97", "1.03"))
        settings = dict(smiles="[OH-]", charge=-1, multiplicity=1, symmetry_aware=True, rmsd_angstrom=.01)

        def review(args):
            return call_mcp_tool(proc, "chem_compute_call_tool", dict(
                server="visualization", tool="visualization_molecular_analysis",
                arguments=dict(args, project_root=str(root), parameters=dict(args["parameters"], **settings))),
                next(ids))["result"]

        starts = review(dict(operation="conformer_inputs", source_path="starts.xyz",
                             engine="pyscf", parameters=dict(review_only=True)))["result"]["candidates"]
        line = json.loads((root/"one.json").read_text())

        def linked(index):
            (root/"r.json").write_text(json.dumps(dict(record, candidate_id=starts[index]["candidate_id"])))
            line["sha256"]["r.json"] = hashlib.sha256((root/"r.json").read_bytes()).hexdigest()
            (root/"one.json").write_text(json.dumps(line))
            return ask(goal, dict(named, source="starts.xyz"))["candidate_template"]["arguments"]

        wrong_start = review(linked(0))
        assert wrong_start["status"] == "blocked"
        args = linked(1)
        result = review(args)["result"]
        audit = result["ir_coverage_review"]
        assert audit["matched_frame_index"] == 1 and audit["completed_candidates"] is None
        assert audit["mirror_preview_scene"]["frame_indices"] == [0, 3]
        assert result["candidates"][2]["duplicate_of_frame_index"] == 1
        assert result["candidates"][3]["ir_evidence"] == "no_matching_receipt_supplied"
        (root/"r.json").write_text(json.dumps(record))
        assert review(args)["status"] == "blocked"

        handoff = ask(mixed)
        spec = handoff["replay_template"]
        assert spec["model"]["charge"] == -1 and not handoff["isotope_intensities_available"]
        assert set(spec["sha256"]) == set(files.values())
        assert spec["isotope_stretch"] == dict(bond=[0, 1], atom_index=1, target_mass_u=pytest.approx(2.0141, abs=.0001),
                                               unconstrained=None)
        assert ask("假如只把羟基那个H换成D,之前的计算够不够?")["replay_template"] == spec
        nested = {role: "目录 A/" + name for role, name in files.items()}
        (root/"目录 A").mkdir()
        for role, name in files.items():
            (root/nested[role]).write_bytes((root/name).read_bytes())
        bound = ask(mixed, nested)["replay_template"]
        assert bound["directions"] == nested["directions"] and set(bound["sha256"]) == set(nested.values())
        assert str(root) not in json.dumps(bound)
        (root/nested["directions"]).unlink()
        (root/nested["directions"]).symlink_to(root/"q.npy")
        rejected = ask(mixed, nested)
        assert "replay_template" not in rejected
        # q.npy is present, but not declared for this request.
        partial = ask(mixed, dict(optimized="r.json", hessian="h.npy"))
        assert partial["missing"] == ["directions"] and "replay_template" not in partial
        for extra in ("水溶液", "B3LYP", "unknown_parameter"):
            assert not ask(mixed + extra)
        state["atom"].append(["H", [0., .97, 0.]])
        record.update(masses=[16., 1., 1.], frequencies_cm1=[121., 3530., 3610.])
        (root/"r.json").write_text(json.dumps(record))
        assert ask(mixed)["missing"] == ["unique_hydrogen_site_required"]
