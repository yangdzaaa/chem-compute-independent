import hashlib
import json

import pytest
from chem_compute_vasp.aimd_trajectory import analyze_collected_aimd, parse_aimd_result
from chem_compute_vasp.project_engine import _native_method_observation
from chem_compute_vasp.text_output import (
    AIMD_TEMPERATURE_HISTORY_SCHEMA_VERSION,
    stream_outcar_summary,
)


@pytest.mark.parametrize("window", [None, 6])
def test_md_effective_nsw_not_echoed_setting_or_number_of_steps_seen(tmp_path, window):
    # VASP 6.2.1, H2 with NSW=7 and NBLOCK=2. Only three pairs were evaluated.
    tags = {"NSW": 7, "NBLOCK": 2, "IBRION": 0, "POTIM": 0.25}
    (tmp_path / "INCAR").write_text("\n".join(f"{k}={v}" for k, v in tags.items()))
    header = "H2\n1\n8 0 0\n0 8 0\n0 0 8\nH\n2\n"
    positions = "0.45 0.5 0.5\n0.55 0.5 0.5\n"
    (tmp_path / "POSCAR").write_text(header + "Direct\n" + positions)
    frames = "".join(f"Direct configuration= {i}\n{positions}" for i in [2, 4, 6])
    (tmp_path / "XDATCAR").write_text(header + frames)
    log = "".join(f"{i} T= 200. E= -6.7\n" for i in range(1, 7))
    (tmp_path / "OSZICAR").write_text(log)
    output = (
        "vasp.6.2.1\n INCAR:\n NSW = 7\n NBLOCK = 2\n\n"
        " NSW = 6 number of steps for IOM\n IBRION = 0 ionic relax: 0-MD\n"
        " NBLOCK = 2; KBLOCK = 1 inner block; outer block\n"
        " POTIM = 0.2500 time-step for ionic-motion\n"
        + "kin. lattice EKIN_LAT= 0.000000 (temperature 200.10 K)\n" * 6
        + "General timing and accounting informations\n"
    )
    outcar = tmp_path / "OUTCAR"
    outcar.write_text(output)
    collected = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    result = parse_aimd_result(tmp_path, window=window)
    sealed = analyze_collected_aimd(tmp_path, tags, collected, stream_outcar_summary(outcar))
    native = _native_method_observation(
        tmp_path, "aimd", {"incar_tags": tags}, stream_outcar_summary(outcar), collected,
    )
    assert "effective_setting_mismatch:NSW" not in native["blockers"]
    assert native["trajectory"]["effective_nsw"] == 6
    for evaluation in (result, sealed):
        assert evaluation["status"] == "ok", evaluation["blockers"]
        assert evaluation["requested_nsw"] == 7
        assert evaluation["effective_nsw"] == 6
        assert evaluation["trajectory_segment_parameters"]["expected_last_step"] == 6
        assert "effective_nsw_differs_from_request" in evaluation["warnings"]
    for broken in (
        output.replace("6 number", "8 number"), output.replace("0.2500", "1.0000"),
        output.split("General timing")[0], output + output, " NSW = 6\n",
    ):
        outcar.write_text(broken)
        assert "trajectory_segment_parameters" not in parse_aimd_result(tmp_path, window=window)
    outcar.write_text(output)
    for bad_header in (header.replace("\nH\n", "\nO\n"), header.replace("0 0 8", "0 8 0")):
        (tmp_path / "XDATCAR").write_text(bad_header + frames)
        assert "trajectory_segment_parameters" not in parse_aimd_result(tmp_path, window=window)


def test_stream_outcar_summary_extracts_explicit_temperature_observations(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        ""
        "  1 T= 300.00 E= -10.0\n"
        " temperature T = 2.50E+02 K\n"
        " kinetic energy = 999.0\n"
        "  2 T= 301.25 E= -9.9\n",
        encoding="utf-8",
    )

    result = stream_outcar_summary(path, buffer_bytes=128)

    assert result["aimd_temperature_history_schema_version"] == (
        AIMD_TEMPERATURE_HISTORY_SCHEMA_VERSION
    )
    assert result["aimd_temperature_history"] == [
        {"observation": 1, "temperature_k": 300.0},
        {"observation": 2, "temperature_k": 250.0},
        {"observation": 3, "temperature_k": 301.25},
    ]
    assert result["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    json.dumps(result, allow_nan=False)


def test_stream_outcar_summary_rejects_invalid_or_ambiguous_temperature_values(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(
        "T= -1 K\nT= nan K\nT= inf K\nT= 1e309 K\n"
        "target temperature = 400 K\nthermostat setting: 350 K\n",
        encoding="utf-8",
    )

    result = stream_outcar_summary(path)

    assert result["aimd_temperature_history"] == []


def test_stream_outcar_summary_without_temperature_keeps_empty_history(tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text("free energy TOTEN = -1.0\n", encoding="utf-8")

    result = stream_outcar_summary(path)

    assert result["aimd_temperature_history"] == []
    assert result["aimd_temperature_history_schema_version"] == (
        AIMD_TEMPERATURE_HISTORY_SCHEMA_VERSION
    )
