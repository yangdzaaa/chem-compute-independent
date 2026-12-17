"""Analytic constrained gradients and evidence recovery through source MCP."""

import asyncio
import hashlib

import pytest
from ase import units
from packages.chem_compute_core.tests._mcp_test_helpers import skill_example
from packages.chem_compute_md.tests.test_aimd_mcp import TOOL, _call, _ok, _router
from packages.chem_compute_md.tests.test_aimd_pwscf_mcp import _discover, _example


def test_blue_moon_integration_checks_window_sources_and_units(tmp_path):
    project = tmp_path.resolve()
    example = skill_example("chem-md-real-compute-runbook", TOOL, case="blue-moon-integration")
    example["project_root"] = str(project)
    windows = example["request"]["windows"]
    log = project / "run.out"
    log.write_text(
        "".join(
            f" *** SCF run converged ***\n ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {step}\n MD| Potential energy [hartree] -2\n"
            for step in range(3)
        )
    )

    async def run():
        async with _router(project) as client:
            schemas = await _discover(client)
            assert schemas[TOOL]["$defs"]["BlueMoonIntegration"]["properties"]["windows"]["minItems"] == 2
            for index, window in enumerate(windows, start=1):
                xyz = project / f"constraint-{index}.xyz"
                xyz.write_text(
                    "".join(f"2\ni={step}, time={step}, E=-2\nO 7.5 0 0\nH {index - .5} 0 0\n" for step in range(3))
                )
                segment = dict(
                    format="cp2k_xyz", path=xyz.name, log_path=log.name,
                    fixed_cell_angstrom=[[8, 0, 0], [0, 8, 0], [0, 0, 8]],
                    timestep_fs=1, expected_last_step=2,
                )
                _ok(await _call(client, project, "ingest", execute=True, store_path=window["store_path"], segments=[segment]))
                factor = 1 if index == 1 else units.mol / units.kJ
                if index == 2:
                    window["options"]["energy_unit"] = "eV"
                # dA/dx = 2x + 1. These nonuniform metric weights cancel the symmetric noise.
                body = "step,time_fs,cv,lambda,metric_weight,metric_correction\n" + "".join(
                    f"{step},{step},{index},{(-2 * index + 1 - noise) / factor},{weight},{2 / factor}\n"
                    for step, (weight, noise) in enumerate([(1, -1), (2, 0), (1, 1)])
                )
                (project / window["observation_path"]).write_text(body)
                window["observation_sha256"] = hashlib.sha256(body.encode()).hexdigest()

            options = windows[1]["options"]
            options["method"]["multiplier_to_gradient_sign"] = 1
            bad = await _example(client, example)
            assert bad["result"] and "multiplier sign" in bad["result"]["message"], repr(bad)
            options["method"]["multiplier_to_gradient_sign"] = -1
            example["request"]["windows"] = windows[::-1]
            bad = (await _example(client, example))["result"]
            assert "increasing order" in bad["message"]
            example["request"]["windows"] = windows
            digest = windows[1]["observation_sha256"]
            windows[1]["observation_sha256"] = windows[0]["observation_sha256"]
            bad = (await _example(client, example))["result"]
            assert "distinct observation receipts" in bad["message"]
            windows[1]["observation_sha256"] = digest

            profile = _ok(await _example(client, example))
            assert profile["gradient_unit"] == "kJ/mol/angstrom"
            assert [item["gradient"] for item in profile["windows"]] == pytest.approx([3, 5])
            assert [item["relative_free_energy_kj_mol"] for item in profile["windows"]] == pytest.approx([0, 4])
            assert all(item["metric_weight_ess"] == pytest.approx(16 / 6) for item in profile["windows"])
            assert len({item["evidence_sha256"] for item in profile["windows"]}) == 2
            assert profile == _ok(await _example(client, example))

    asyncio.run(run())


def test_blue_moon_first_sample_after_gap_is_rejected(tmp_path):
    project = tmp_path.resolve()
    xyz = project / "gapped.xyz"
    log = project / "gapped.out"
    xyz.write_text(
        "".join(
            f"2\ni={step}, time={step}, E=-2\nO 7.5 0 0\nH 1 0 0\n"
            for step in (0, 2, 3)
        )
    )
    csv_path = project / "gradient.csv"
    body = "step,time_fs,cv,lambda,metric_weight,metric_correction\n2,2,1,0,1,0\n3,3,1,0,1,0\n"
    csv_path.write_text(body)
    log.write_text(
        "".join(
            " *** SCF run converged ***\n"
            " ENERGY| Total FORCE_EVAL ( QS ) energy (a.u.): -2\n"
            f" MD| Step number {step}\n MD| Time [fs] {step}\n"
            " MD| Potential energy [hartree] -2\n"
            for step in (0, 2, 3)
        )
    )
    options = dict(
        cv_unit="angstrom", temperature_k=300, energy_unit="kJ/mol", method_ref="test-method",
        method=dict(kind="blue_moon", target=1, target_tolerance=0.01, multiplier_to_gradient_sign=1),
    )
    payload = dict(
        project_root=str(project),
        request=dict(
            operation="ingest", store_path="gapped.db", execute=True,
            segments=[dict(format="cp2k_xyz", path=xyz.name, expected_last_step=3,
                           log_path=log.name,
                           fixed_cell_angstrom=[[8, 0, 0], [0, 8, 0], [0, 0, 8]])],
        ),
    )

    async def run():
        async with _router(project) as client:
            _ok(
                await _call(
                    client,
                    project,
                    "ingest",
                    execute=True,
                    store_path="gapped.db",
                    segments=payload["request"]["segments"],
                )
            )
            reply = await _call(
                client, project, "bias_evidence", store_path="gapped.db",
                observation_path=csv_path.name, observation_sha256=hashlib.sha256(body.encode()).hexdigest(),
                options=options,
            )
            assert reply["result"]["status"] == "blocked"
            assert "trajectory discontinuity" in reply["result"]["message"]

    asyncio.run(run())
