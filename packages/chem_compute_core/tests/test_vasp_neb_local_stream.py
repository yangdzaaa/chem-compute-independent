"""Local VASP/NEB terminal evidence across the bounded transport window."""

from itertools import count

from _mcp_test_helpers import call_mcp_tool, initialize_mcp, skill_example, start_mcp_server
from jsonschema import Draft202012Validator

STRUCTURE = "H\n1\n10 0 0\n0 10 0\n0 0 10\nH\n1\nDirect\n0 0 0\n"
HEADER = " vasp.6.2.1\n executed on Linux\n"
PADDING = " bounded padding\n" * 20000
FRAME = """ Iteration 15( 1)
 POSITION TOTAL-FORCE
 ---
 0 0 0 0.2 0 0
 ---
 total drift: 0 0 0
 free energy TOTEN = -2 eV
 energy(sigma->0) = -2
 NEB: projections on to tangent (spring, REAL) 0.03 0.2
 FORCES: max atom, RMS 0.03 0.02
"""
END = " General timing and accounting informations for this job:\n Voluntary context switches: 12\n"


def test_local_terminal_images(tmp_path):
    workdir = tmp_path / "band"
    workdir.mkdir()
    (workdir / "INCAR").write_text("IMAGES=1\n")
    for name in ("00", "01", "02"):
        (workdir / name).mkdir()
        (workdir / name / "POSCAR").write_text(STRUCTURE)
    (workdir / "01/CONTCAR").write_text(STRUCTURE)
    osz = workdir / "01/OSZICAR"
    osz.write_text("15 F= -2 E0= -2\n")
    req = skill_example("chem-vasp-real-compute-runbook", "vasp_parse_neb", case="local_terminal_images")
    assert (req["server"], req["tool"]) == ("vasp", "vasp_parse_neb")
    req["arguments"]["workdir"] = str(workdir)
    env = {"CHEM_COMPUTE_PROJECT_ROOT": str(tmp_path), "CHEM_COMPUTE_EVIDENCE_ROOT": str(tmp_path / "evidence")}
    with start_mcp_server("compute", env_overrides=env) as proc:
        initialize_mcp(proc)
        schema = call_mcp_tool(proc, "chem_compute_list_tools",
                               {"server": "vasp", "tool": "vasp_parse_neb", "detail": "full"}, 2)
        Draft202012Validator(schema["tools"][0]["inputSchema"]).validate(req["arguments"])
        calls = count(3)

        def read(text):
            (workdir / "01/OUTCAR").write_text(text)
            result = call_mcp_tool(proc, "chem_compute_call_tool", req, next(calls))["result"]
            first, row, last = result["images"]
            assert first["parser_blockers"] == last["parser_blockers"] == ["endpoint_output_missing"]
            assert result["status"] == "partial"
            return row

        prior = " Iteration 14( 2)\n reached required accuracy\n"
        original = HEADER + prior + PADDING + FRAME + END
        row = read(original)
        assert row["parser_blockers"] == ["internal_image_accuracy_not_reached"]
        assert row["runtime_fatal_status"] == "none_observed"
        assert row["ionic_step"] == 15 and row["final_energy_ev"] == -2
        assert row["neb_optimizer_max_force_ev_per_ang"] == 0.03 and row["tangent_force_ev_per_ang"] == 0.2
        assert read(original.replace("bounded padding", " VERY BAD NEWS!", 1))["runtime_fatal_markers"] == [
            "very_bad_news"
        ]
        assert read(original) == row
        reached = original.replace(END, " reached required accuracy\n" + END)
        assert read(reached)["parser_blockers"] == []
        # A native band table can push the last electronic iteration header
        # outside the retained 256 KiB even when its entire force footer fits.
        dense = HEADER + FRAME.replace(" POSITION", " EDIFF is reached\n" + PADDING + " POSITION") + END
        outside = read(dense)
        assert outside["outcar_ionic_step"] == 15 and outside["electronic_stop"] == "ediff_reported"
        assert outside["required_accuracy"] == "not_reached"
        assert outside["contcar_force_frame"]["status"] == "matching_positions"
        failed = read(dense.replace("EDIFF is reached", "EDIFF was not reached"))
        assert "outcar_final_electronic_failure" in failed["parser_blockers"]
        mismatch = read(dense.replace("15(", "16("))
        assert "oszicar_outcar_step_mismatch" in mismatch["parser_blockers"]
        assert mismatch.get("neb_optimizer_max_force_ev_per_ang") is None
        osz.unlink()
        independent = read(dense)
        assert independent["parser_blockers"] == ["oszicar_has_no_ionic_step", "internal_image_accuracy_not_reached"]
        assert independent["ionic_step"] is None and independent["outcar_ionic_step"] == 15
        assert independent["neb_optimizer_max_force_ev_per_ang"] == .03
        assert independent["tangent_force_ev_per_ang"] == .2
        assert read(dense + HEADER).get("outcar_ionic_step") is None
        osz.write_text("15 F= -2 E0= -2\n")
        conflict = read(reached.replace(" Iteration 15( 1)", FRAME + " Iteration 15( 2)"))
        assert "duplicate_ionic_force_table" in conflict["parser_blockers"]
        assert conflict.get("neb_optimizer_max_force_ev_per_ang") is None
        for bad in (reached[:-4], HEADER + reached, reached + HEADER, reached.replace(PADDING, "")[:-4],
                    HEADER + "x" * 300000 + "\n" + FRAME + END):
            damaged = read(bad)
            assert damaged["runtime_fatal_status"] == damaged["required_accuracy"] == "unknown"
            assert "outcar_truncated_before_runtime_fatal_evidence" in damaged["parser_blockers"]
        appended = read(reached + " Iteration 15( 2)\n")
        assert appended["max_force_ev_per_ang"] is None and appended["required_accuracy"] == "unknown"
        osz.write_text("15 F= -2 E0= -2")
        assert "oszicar_last_ionic_step_invalid" in read(original)["parser_blockers"]
        osz.write_text("15 F= -2 E0= -2\n")
        assert read(original) == row


def test_vtst_workbook_uses_only_the_terminal_force_pair(tmp_path):
    from openpyxl import load_workbook

    (tmp_path / "neb.dat").write_text("0 0\n1 0.3\n2 0.1\n")
    for i in range(3):
        (tmp_path / f"{i:02d}").mkdir()
    old = FRAME.replace("15(", "14(").replace("0.03 0.02", "0.11 0.05").replace(
        " NEB:", " NEB: forces: par spring, perp REAL, dneb 0 0.22 0\n NEB:", 1,
    )
    (tmp_path / "01/OUTCAR").write_text(HEADER + old + FRAME + END)
    req = skill_example("chem-vasp-real-compute-runbook", "vtst_neb_summarize", case="export_band")
    req["arguments"]["workdir"] = str(tmp_path)
    with start_mcp_server("compute") as proc:
        initialize_mcp(proc)
        result = call_mcp_tool(proc, "chem_compute_call_tool", req, 2)["result"]
    assert result["status"] == "ok"
    assert result["images"][1]["recent_perpendicular_and_optimizer_ev_per_ang"] == [[0.22, 0.11]]
    book = load_workbook(tmp_path / "neb-report/profile.xlsx")
    assert book.active["F3"].value is None
    assert book.active["G3"].value == 0.03
    assert book.active["I3"].value == 15
    book.close()


def test_local_scan_budget_changed_file_and_broken_encoding(tmp_path, monkeypatch):
    from _mcp_router_helpers import load_mcp_module

    from chem_compute_core import log_stream

    reader = load_mcp_module("servers.vasp_neb_observation")
    scan = log_stream.scan_text_log
    path = tmp_path / "OUTCAR"
    text = HEADER + PADDING + FRAME + END
    path.write_text(text)
    size = path.stat().st_size
    scans = {}

    def mutate(*args, **kwargs):
        return {**scan(*args, **kwargs), "source_unchanged": False}

    monkeypatch.setattr(log_stream, "scan_text_log", mutate)
    tail, _ = reader._local_neb_parser_file(path, "OUTCAR", scans=scans, scan_budget=size-1)
    assert tail.truncated and tail.text.endswith(END) and scans == {}
    changed, _ = reader._local_neb_parser_file(path, "OUTCAR", scans=scans, scan_budget=size)
    assert changed.truncated and not changed.text and not scans[tmp_path.name].complete
    monkeypatch.setattr(log_stream, "scan_text_log", scan)
    good, _ = reader._local_neb_parser_file(path, "OUTCAR", scans=scans, scan_budget=size)
    assert good.truncated and good.text.endswith(END) and scans[tmp_path.name].complete
    path.write_bytes(HEADER.encode() + b"\xff\n" + (FRAME + END).encode())
    broken, _ = reader._local_neb_parser_file(path, "OUTCAR", scans=scans, scan_budget=size)
    assert broken.exists and not scans[tmp_path.name].complete and broken.text.endswith(END)


def test_streamed_cache_retains_final_cycle_with_full_scan_identity(tmp_path, monkeypatch):
    import hashlib

    from _mcp_router_helpers import load_mcp_module

    reader = load_mcp_module("servers.vasp_neb_observation")
    scan = reader.scan_local_outcar
    (tmp_path / "INCAR").write_text("IMAGES=1\n")
    for name in ("00", "01", "02"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "POSCAR").write_text(STRUCTURE)
    (tmp_path / "01/CONTCAR").write_text(STRUCTURE)
    (tmp_path / "01/OSZICAR").write_text("15 F= -2 E0= -2\n")
    path = tmp_path / "01/OUTCAR"
    limit = reader.VASP_NEB_PARSER_FILE_LIMITS["OUTCAR"]
    original = HEADER + PADDING + FRAME.replace("15(", "14(") + FRAME + END

    def old_tail(path, size, limit, **kwargs):
        _, result = scan(path, size, limit, **kwargs)
        return path.read_bytes()[-limit:].partition(b"\n")[2].decode(), result

    for content in (original, original.replace("bounded padding", " VERY BAD NEWS!", 1),
                    original + HEADER, original + " Iteration 15( 2)\n", original[:-5]):
        path.write_text(content)
        text, observed = scan(path, path.stat().st_size, limit)
        assert observed.sha256 == hashlib.sha256(content.encode()).hexdigest()
        assert text.startswith("Iteration 15(") and len(text) < 512
        current = reader.vasp_parse_neb({"workdir": str(tmp_path)})
        with monkeypatch.context() as patch:
            patch.setattr(reader, "scan_local_outcar", old_tail)
            previous = reader.vasp_parse_neb({"workdir": str(tmp_path)})
        for key in ("images", "status", "parser_blockers"):
            assert current[key] == previous[key]

    # Complete logs without a local magnetization table are "missing", not "unknown".
    compact = HEADER + FRAME + END
    path.write_text(compact)
    assert scan(path, path.stat().st_size, limit)[0] == compact
    assert reader.vasp_parse_neb({"workdir": str(tmp_path)})["images"][1]["local_moments_status"] == "missing"


def test_vtst_sampled_profile_remains_readable_when_native_outputs_diverge(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    summarize = load_mcp_module("mcp_vaspkit_tools").vtst_neb_summarize
    profile = tmp_path / "neb.dat"
    profile.write_text("0 0.0000\n1 0.4000\n2 0.3000\n3 0.1000\n")
    for i, energy in enumerate((-3., -2.6, -2.7, -2.9)):
        image = tmp_path / f"{i:02d}"
        image.mkdir()
        endpoint = i in (0, 3)
        (image / ("POSCAR" if endpoint else "CONTCAR")).write_text(STRUCTURE)
        frame = FRAME.replace("-2 eV", f"{energy - i*.01:.8f} eV").replace("= -2\n", f"= {energy:.8f}\n")
        frame = frame.replace(" NEB: projections", " NEB: forces: par spring, perp REAL, dneb 0 0.1 0\n NEB: projections")
        (image / "OUTCAR").write_text(HEADER + (frame.replace("15(", "2(") if endpoint else frame) + END)

    def read():
        return summarize({"workdir": str(tmp_path)})

    sample = read()
    review = sample["current_output_review"]
    assert sample["status"] == "ok" and review["status"] == "unverified"
    assert review["energy_comparison"]["sigma0"]["common_offset_within_print_precision"]
    assert not review["energy_comparison"]["TOTEN"]["common_offset_within_print_precision"]
    assert not review["source_binding_verified"] and not review["saddle_verified"]
    assert review["internal_ionic_steps"] == {"01": 15, "02": 15}
    path = tmp_path / "02/OUTCAR"
    original = path.read_text()
    path.write_text(original.replace("15(", "14("))
    lag = read()
    assert lag["status"] == "partial" and lag["current_output_review"]["behind_highest_step"] == ["02"]
    path.write_text(original + "Iteration 16( 1)\n")
    torn = read()
    assert torn["images"][2]["max_force"] is None
    assert torn["images"][2]["outcar_energies_ev"] == {}
    assert torn["current_output_review"]["missing_current_force_pair"] == ["02"]
    assert torn["current_output_review"]["energy_comparison"] == {}
    path.write_text(original)
    endpoint = tmp_path / "03/POSCAR"
    endpoint.write_text(STRUCTURE.replace("Direct\n0", "Direct\n0.1"))
    bad = read()
    assert bad["images"][3]["endpoint_force_frame"]["status"] == "different_positions"
    assert bad["current_output_review"]["endpoint_position_conflicts"] == ["03"]
    for result in (lag, torn, bad):
        assert result["status"] == "partial" and result["barrier"] == sample["barrier"]
        assert "ts_candidate" not in result["geometry_review"]
    endpoint.write_text(STRUCTURE)
    profile.write_text(profile.read_text().replace("0.4000", "0.4800"))
    stale = read()
    assert stale["current_output_review"]["conflicts"] == ["sampled_energy_offsets_disagree"]
    assert stale["status"] == "partial" and stale["barrier"] == .48


def test_sampled_peak_is_not_a_mixed_step_or_restart_maximum(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    summarize = load_mcp_module("mcp_vaspkit_tools").vtst_neb_summarize
    (tmp_path / "neb.dat").write_text("0 0\n1 0.8\n2 0.5\n3 0.1\n")

    def frame(step, energy):
        text = FRAME.replace("15(", f"{step}(").replace("-2", str(energy))
        return text.replace(" NEB: projections", " NEB: forces: par spring, perp REAL, dneb 0 0.1 0\n NEB: projections")

    for i, energy in enumerate((-3., -2.2, -2.5, -2.9)):
        image = tmp_path / f"{i:02d}"
        image.mkdir()
        endpoint = i in (0, 3)
        (image / ("POSCAR" if endpoint else "CONTCAR")).write_text(STRUCTURE)
        text = frame(7, energy) if endpoint else frame(1, -3 + .1*i) + frame(2, energy)
        (image / "OUTCAR").write_text(HEADER + text)

    def review():
        return summarize({"workdir": str(tmp_path)})["current_output_review"]

    current = review()
    history = current["internal_peak_history"]
    assert [(h["step"], h["highest_internal_images"]["sigma0"]) for h in history] == [(1, ["02"]), (2, ["01"])]
    assert history[-1]["current_for_all"] and not current["saddle_verified"]
    path = tmp_path / "01/OUTCAR"
    original = path.read_text()
    path.write_text(HEADER + frame(1, -2.9))
    lag = review()
    assert lag["internal_peak_history"] == history[:1]
    assert lag["energy_comparison"] == {} and lag["conflicts"] == ["internal_ionic_step_mismatch"]
    path.write_text(HEADER + frame(1, -2.9) + frame(2, -2.2).replace(" 0 0 0 0.2 0 0\n", ""))
    assert review()["internal_peak_history"] == history[:1]
    path.write_text(original + original)
    reset = review()
    assert reset["internal_peak_history"] == [] and reset["energy_comparison"] == {}
    assert "internal_run_reset_mismatch" in reset["conflicts"]


def test_endpoint_row_review_keeps_reordered_positions_in_conflict(tmp_path):
    from _mcp_router_helpers import load_mcp_module

    summarize = load_mcp_module("mcp_vaspkit_tools").vtst_neb_summarize
    (tmp_path / "neb.dat").write_text("0 0\n1 0.8\n2 0.1\n")
    structure = STRUCTURE.replace("1\nDirect", "2\nDirect") + "0.4 0 0\n"
    for i in range(3):
        image = tmp_path / f"{i:02d}"
        image.mkdir()
        (image / ("CONTCAR" if i == 1 else "POSCAR")).write_text(structure)
    path = tmp_path / "02/OUTCAR"
    poscar = path.with_name("POSCAR")

    def review(first, second):
        path.write_text(HEADER + FRAME.replace(" 0 0 0 0.2 0 0", f" {first} 0 0 0.2 0 0\n {second} 0 0 0 0 0"))
        report = summarize({"workdir": str(tmp_path)})
        frame = report["images"][-1]["endpoint_force_frame"]
        if frame["status"] == "different_positions":
            assert report["current_output_review"]["endpoint_position_conflicts"] == ["02"]
            assert report["status"] == "partial" and report["barrier"] == .8
            assert "ts_candidate" not in report["geometry_review"]
            assert not frame["row_review"]["mapping_verified"]
        return frame

    assert review(10, -6)["status"] == "matching_positions"
    swapped = review(-6, 10)
    assert abs(swapped["maximum_position_difference_angstrom"] - 4) < 1e-12
    detail = swapped["row_review"]
    assert detail["status"] == "nearest_sites_reordered"
    assert detail["first_changed_rows"][0] == {"outcar_row_1based": 1, "nearest_poscar_row_1based": 2}
    assert detail["maximum_nearest_distance_angstrom"] < 1e-12
    assert review(4.1, 0)["row_review"]["residual_exceeds_ordered_tolerance"]
    assert review(.2, 4)["row_review"]["status"] == "same_order_still_displaced"
    assert review(2, 4)["row_review"]["status"] == "ambiguous_nearest_sites"
    assert review(.2, .3)["row_review"]["status"] == "non_bijective_nearest_sites"
    assert poscar.read_text() == structure
    poscar.write_text(structure.replace("H\n2\n", "H F\n1 1\n"))
    assert review(4, 0)["row_review"]["status"] == "crosses_poscar_species"
