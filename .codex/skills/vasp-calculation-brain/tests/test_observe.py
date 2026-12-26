import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vasp_brain.observe import (
    observe_calculation,
    observe_oszicar,
    observe_outcar,
    observe_vasprun_xml,
)


class ObserveTests(unittest.TestCase):
    def test_evidence_digest_uses_the_parsed_bytes_in_a_single_read(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, reader, data in (
                ("OUTCAR", observe_outcar, b"vasp.6.2.1\r\n\xff\r\n"),
                ("OSZICAR", observe_oszicar, b" 1 F= -2 E0= -2 d E = -1\r\n"),
                ("vasprun.xml", observe_vasprun_xml, b"<bad></other>" + b"x" * 50000),
            ):
                path = Path(directory) / name
                path.write_bytes(data)
                with self.subTest(name=name), patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
                    observed = reader(path)
                    self.assertEqual(observed["sha256"], hashlib.sha256(data).hexdigest())
                    self.assertTrue(observed["source_unchanged"])
                    self.assertEqual(opened.call_count, 1)

    def test_empty_new_force_table_and_invalid_energy_do_not_reuse_prior_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OUTCAR"
            path.write_text("POSITION TOTAL-FORCE\n---\n0 0 0 0 0 0.1\n---\nfree energy TOTEN = -1\n"
                            "free energy TOTEN = -2***\nPOSITION TOTAL-FORCE\n---\n")
            current = observe_outcar(path)
            self.assertIsNone(current["ionic"]["last"])
            self.assertFalse(current["ionic"]["latest_force_block_complete"])
            self.assertEqual(len(current["ionic"]["recent"]), 1)
            self.assertIsNone(current["energies"]["last"])

    def test_truncated_force_table_followed_by_accuracy_cannot_supply_active_force(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OUTCAR"
            context = {"geometry_binding": "verified_same_equilibrium_geometry",
                       "evidence_ids": ["mask"], "active_cartesian": [[True] * 3]}
            for count, ending in ((1, "reached required accuracy"), (2, "---"), (1, "0 0 0 nan 0 0")):
                with self.subTest(count=count, ending=ending):
                    path.write_text(f"IBRION = 2\nNIONS = {count}\nPOSITION TOTAL-FORCE\n---\n0 0 0 0 .01 0\n{ending}\n")
                    last = observe_outcar(path, force_context=context)["ionic"]["last"]
                    self.assertFalse(last["table_complete"])
                    self.assertIsNone(last["active_force_max"])

    def test_new_launch_resets_electronic_force_and_energy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OUTCAR"
            path.write_text("vasp.6.2.1\nIteration 1( 1)\naborting loop because EDIFF is reached\n"
                            "POSITION TOTAL-FORCE\n---\n0 0 0 0 0 .01\n---\nfree energy TOTEN = -10\n"
                            "vasp.6.2.1\n")
            current = observe_outcar(path)
            self.assertEqual(current["electronic"]["final_status"], "unknown")
            self.assertIsNone(current["ionic"]["last"])
            self.assertIsNone(current["energies"]["last"])

    def test_xml_energies_are_bound_to_one_based_closed_ionic_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vasprun.xml"
            path.write_text("<modeling><calculation><scstep><energy><i name='e_fr_energy'>-5</i></energy>"
                            "</scstep><energy><i name='e_fr_energy'>-4</i></energy></calculation>"
                            "<calculation><energy><i name='e_fr_energy'>-3</i></energy>")
            observed = observe_vasprun_xml(path)
            self.assertEqual(observed["calculations"], 1)
            self.assertEqual(observed["energies"], [{"name": "e_fr_energy", "value": -4, "calculation": 1}])
            self.assertEqual(observed["status"], "partial_or_invalid")

    def test_oszicar_rejects_overflow_and_damaged_exponent_without_losing_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OSZICAR"
            path.write_text(" 1 F= -2 E0= -2 d E = 0.00 mag= 0.0\n"
                            "DAV: 1 -1E+999 0 0 100 2.3\n"
                            " 2 F= -3 E0= -3 d E = -3.0E+\n"
                            " 3 F= -4E+999 E0= -4 d E = 0\n")
            observed = observe_oszicar(path)
            self.assertEqual(observed["last"]["ionic_step"], 1)
            self.assertEqual(observed["unparsed_ionic_lines"], 2)
            self.assertEqual(observed["electronic"]["unparsed_lines"], 1)
            self.assertIsNone(observed["electronic"]["last"])

    def test_first_scf_keeps_numeric_evidence_before_any_ionic_step(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OSZICAR"
            path.write_text(
                " N E dE d eps ncg rms rms(c)\n"
                "DAV: 1 1.2D+03 1.2D+03 -3.0D+02 100 9.0D+00\n"
                "DAV: 2 -2.0E+02 -1.4E+03 -2.0E+02 120 8.0E+00 7.0E+01\n"
                "DAV: 3 1.5E+05 1.502E+05 -1.0E+02 130 7.0E+00 7.8E+01\n"
            )
            observed = observe_oszicar(path, keep=2)
            self.assertEqual(observed["records"], [])
            recent = observed["electronic"]["recent"]
            self.assertEqual(len(recent), 2)
            self.assertEqual(recent[-1]["delta_e"], 150200.0)
            self.assertEqual(recent[-1]["rms_charge"], 78.0)
            self.assertEqual(observed["electronic"]["trend_status"], "requires_model_review")

    def test_scf_tail_does_not_mix_cycles_or_invent_missing_charge_residual(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OSZICAR"
            path.write_text(
                "DAV: 9 -100 -0.001 -0.002 100 0.01 0.02\n"
                " 1 F= -100 E0= -100 d E = -0.001\n"
                "DAV: 1 -101 -1 -0.1 100 0.1\n"
                "DAV: 2 -101.1 -0.1 -0.01 100 0.01 0.03\n"
                "DAV: 3 **** -0.1 -0.01 100 0.01\n"
            )
            observed = observe_oszicar(path)
            current = observed["electronic"]["current_cycle_recent"]
            self.assertEqual([item["iteration"] for item in current], [1, 2])
            self.assertIsNone(current[0]["rms_charge"])
            self.assertEqual(observed["last"]["ionic_step"], 1)
            self.assertEqual(observed["electronic"]["unparsed_lines"], 1)

    def test_nelm_is_diagnostic_not_convergence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OUTCAR"
            path.write_text("vasp.6.5.0\n NELM = 60\n DAV: 60 -0.1\n", encoding="utf-8")
            observed = observe_outcar(path)
            codes = {item["code"] for item in observed["diagnostics"]}
            self.assertIn("NELM_REACHED", codes)
            self.assertEqual(observed["electronic"]["convergence_markers"], 0)

    def test_missing_output_is_explicit(self):
        observed = observe_calculation("/definitely/missing/OUTCAR")
        self.assertEqual(observed["files"]["missing"], ["OUTCAR"])

    def test_force_block_is_bounded_and_summarized(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "OUTCAR"
            path.write_text("POSITION                                       TOTAL-FORCE (eV/Angst)\n -----------------------------------------------------------------------------------\n 0.0 0.0 0.0  0.10 0.00 0.00\n 0.0 0.0 0.0  0.00 0.20 0.00\n\n", encoding="utf-8")
            observed = observe_outcar(path)
            self.assertAlmostEqual(observed["ionic"]["last"]["force_max"], 0.20)
            self.assertEqual(observed["ionic"]["last"]["atom_count"], 2)

    def test_vasprun_iterparse_reports_partial_xml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vasprun.xml"
            path.write_text("<model><calculation><energy><i name='e_fr_energy'>-1.2</i></energy></calculation>", encoding="utf-8")
            observed = observe_vasprun_xml(path)
            self.assertEqual(observed["calculations"], 1)
            self.assertEqual(observed["energies"][0]["value"], -1.2)
            self.assertEqual(observed["status"], "partial_or_invalid")


if __name__ == "__main__":
    unittest.main()
