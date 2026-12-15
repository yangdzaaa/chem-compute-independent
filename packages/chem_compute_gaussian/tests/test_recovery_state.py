from pathlib import Path

import pytest
from chem_compute_gaussian.project_engine import GaussianProjectEngine


@pytest.mark.parametrize(("state", "field"), [("1 2", "charge"), ("0 3", "multiplicity")])
def test_collected_h2_singlet_cannot_restart_different_state(state, field):
    path = (
        Path(__file__).resolve().parents[2]
        / "chem_compute_core/tests/fixtures/reference_state_calibration/h2_thermo_41472.log"
    )
    inp = f"#p hf/sto-3g sp\n\nH2\n\n{state}\nH 0 0 0\nH 0 0 0.8\n\n".encode()
    with pytest.raises(ValueError, match=f"gaussian_final_geometry_{field}_mismatch"):
        GaussianProjectEngine(None).final_geometry_inputs(
            {"h2.gjf": inp}, path, {"input_file": "h2.gjf"}
        )
