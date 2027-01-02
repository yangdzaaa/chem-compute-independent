"""Synthetic geometry-only restart with an uphill last step and a newer trial."""
from test_modeling_offline_handoffs import _router


def test_nsw_limit_and_last_evaluated_geometry(tmp_path):
    pos = ("CuH\n1\n6 0 0\n0 6 0\n0 0 16\nCu H\n1 1\nSelective dynamics\nCartesian\n"
           "0 0 5 F F F\n0 0 6.5 T T T\n")
    (tmp_path / "POSCAR").write_text(pos)
    trial = pos.replace("6.5", "6.8")
    (tmp_path / "CONTCAR").write_text(trial)
    request = {"workdir": str(tmp_path)}

    def write(*, threshold=-0.02, last_force=0.06, marker=False, limit=3, ibrion=2):
        tags = f"NSW = {limit}\nIBRION = {ibrion}\nISIF = 2\nEDIFF = 1E-5\nEDIFFG = {threshold}\nNELM = 60\n"
        (tmp_path / "INCAR").write_text(tags)
        raw = ("vasp.6.4.3\n" + tags + "VRHFIN =Cu: s1\nVRHFIN =H: s1\nions per type = 1 1\nNIONS = 2\n"
               "direct lattice vectors reciprocal lattice vectors\n6 0 0\n0 6 0\n0 0 16\n"
               "position of ions in fractional coordinates (direct lattice)\n0 0 .3125\n0 0 .40625\n\n")
        rows = [(6.5, -10., 0.22), (6.6, -10.1, 0.12), (6.7, -10.07, last_force)]
        for i, (z, energy, force) in enumerate(rows[:3 if limit else 1], 1):
            raw += (
                f"Iteration {i}( 1)\naborting loop because EDIFF is reached\n"
                f"POSITION TOTAL-FORCE (eV/Angst)\n---\n0 0 5 0 0 -0.3\n0 0 {z} 0 0 {force}\n---\n"
                f"FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)\nfree energy TOTEN = {energy} eV\n"
                f"energy without entropy= {energy} energy(sigma->0) = {energy}\n"
            )
        if marker:
            raw += "reached required accuracy - stopping structural energy minimisation\n"
        (tmp_path / "OUTCAR").write_text(raw + "General timing and accounting informations\n")

    with _router(tmp_path) as run:
        def diagnose(**kwargs):
            write(**kwargs)
            return run("vasp_diagnose_convergence", request)["convergence"]

        missed = diagnose()
        assert missed["status"] == "not_converged"
        assert missed["evidence"]["step_budget_reached"]
        assert missed["evidence"]["active_max_force_ev_per_ang"] == 0.06
        advice = run("vasp_recovery_advice", dict(request, candidate_iteration="last_scf_converged"))
        assert advice["recovery_evidence"]["contcar_may_be_trial"]
        candidate = advice["geometry_candidate"]
        assert candidate["ionic_iteration"] == 3 and candidate["free_energy_ev"] == -10.07
        assert "6.7 T T T" in candidate["preview"]["arguments"]["poscar_content"]
        assert (tmp_path / "CONTCAR").read_text() == trial
        assert diagnose(threshold=0.02, last_force=0.01)["status"] == "not_converged"
        assert diagnose(threshold=0.05)["status"] == "unknown"
        assert diagnose(last_force=0.01)["status"] == "unknown"
        assert diagnose(limit=4)["status"] == "unknown"
        assert "step_budget_reached" not in diagnose(ibrion=0)["evidence"]
        assert diagnose(limit=0, ibrion=-1)["mode"] == "electronic_only"
        (tmp_path / "CONTCAR").write_text(pos.replace("6.5", "6.7"))
        assert diagnose(last_force=0.01, marker=True)["status"] == "converged"
