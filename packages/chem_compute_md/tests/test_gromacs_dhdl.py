"""Exercise native GROMACS XVG semantics and the source MCP entry."""

import asyncio
import hashlib
from pathlib import Path

import numpy as np
import pytest
from chem_compute_md.free_energy import (
    R_KJ_MOL_K,
    FreeEnergyIdentifiabilityError,
    estimate_gromacs_dhdl,
)


def _write(path, state, states, potential, *, temperature=300, targets=None, times=None):
    vector = states[state]
    names = "fep-lambda" if len(vector) == 1 else "(coul-lambda, vdw-lambda)"

    def label(values):
        return f"{values[0]:.4f}" if len(values) == 1 else str(tuple(values))

    targets = list(range(len(states))) if targets is None else targets
    rows = [
        '@ xaxis label "Time (ps)"',
        r'@ yaxis label "dH/d\xl\f{} and \xD\f{}H (kJ/mol)"',
        rf'@ subtitle "T = {temperature} (K) \xl\f{{}} state {state}: {names} = {label(vector)}"',
        '@ s0 legend "Potential Energy (kJ/mol)"',
        r'@ s1 legend "dH/d\xl\f{} fep-lambda"',
    ]
    rows.extend(
        rf'@ s{column} legend "\xD\f{{}}H \xl\f{{}} to {label(states[target])}"'
        for column, target in enumerate(targets, 2)
    )
    rows.append(f'@ s{2 + len(targets)} legend "pV (kJ/mol)"')
    if times is None:
        times = range(potential.shape[1])
    for time, values in zip(times, potential.T, strict=True):
        differences = [values[target] - values[state] for target in targets]
        rows.append(" ".join(map(str, [time, values[state], state + 1, *differences, 100 + time])))
    path.write_text("\n".join(rows) + "\n")


def test_native_dhdl_mcp_missing_window_bad_identity_and_recovery(tmp_path):
    from mcp.client.stdio import stdio_client
    from packages.chem_compute_core.tests._mcp_test_helpers import (
        router_stdio_parameters,
        skill_example,
    )

    from mcp import ClientSession

    pymbar = pytest.importorskip("pymbar")
    alchemlyb = pytest.importorskip("alchemlyb.parsing.gmx")
    pd = pytest.importorskip("pandas")
    name = "md_analysis_free_energy"
    args = skill_example("chem-md-real-compute-runbook", name, case="gromacs_dhdl_native_mbar")
    states = args["gromacs_lambda_states"]
    source_potentials = []
    for window in args["gromacs_dhdl_windows"]:
        index = window["state_index"]
        file = tmp_path / window["path"]
        window["path"] = str(file)
        x = np.random.default_rng(index).normal(index / 2, 1, 8)
        potential = (x - np.array(states)) ** 2 / 2 + np.arange(3)[:, None]
        _write(file, index, states, potential, targets=[2, 0, 1])
        source_potentials.append(potential[:, 1:7])

    async def invoke():
        async with (
            stdio_client(router_stdio_parameters(tmp_path)) as streams,
            ClientSession(*streams) as session,
        ):
            await session.initialize()
            await session.call_tool("chem_compute_list_servers", {})
            schema = await session.call_tool(
                "chem_compute_list_tools", dict(server="md-analysis", tool=name, detail="full")
            )
            props = schema.structuredContent["tools"][0]["inputSchema"]["properties"]
            assert "gromacs_lambda_states" in props

            async def call(options):
                response = await session.call_tool(
                    "chem_compute_call_tool", dict(server="md-analysis", tool=name, arguments=options)
                )
                return response.structuredContent

            windows = args["gromacs_dhdl_windows"]
            missing = await call(args | dict(gromacs_dhdl_windows=[windows[0], windows[-1]]))
            assert missing["result"]["identifiability"]["missing_state_indices"] == [1]
            wrong_temperature = await call(args | dict(temperature_k=310))
            assert "subtitle temperature" in wrong_temperature["result"]["diagnostic"]
            middle = Path(windows[1]["path"])
            saved = middle.read_text()
            middle.write_text(saved.replace('fep-lambda"', 'fep-lambda (kcal/mol)"'))
            conflict = await call(args)
            assert conflict["status"] == "blocked"
            diagnostic = conflict["result"]["diagnostic"]
            for term in (middle.name, "state_index=1", "s1", "column 2", "kcal/mol", "kJ/mol"):
                assert term in diagnostic
            middle.write_text(saved)
            bad_state = await call(args | dict(gromacs_lambda_states=[[0], [0.6], [1]]))
            assert "foreign-state lambda" in bad_state["result"]["diagnostic"]
            original = Path(windows[0]["path"]).read_bytes()
            binding = dict(
                expected_last_time_ps=7, expected_sha256=hashlib.sha256(original).hexdigest()
            )
            exact_source = args | dict(gromacs_dhdl_windows=[windows[0] | binding, *windows[1:]])
            Path(windows[0]["path"]).write_bytes(original.rstrip(b"\n"))
            partial_record = await call(exact_source)
            assert "incomplete XVG data record" in partial_record["result"]["diagnostic"]
            Path(windows[0]["path"]).write_bytes(original + b"# Replacement\n")
            wrong_source = await call(exact_source)
            assert "SHA-256 differs" in wrong_source["result"]["diagnostic"]
            Path(windows[0]["path"]).write_bytes(original)
            wrong_end = await call(args | dict(
                gromacs_dhdl_windows=[windows[0] | {"expected_last_time_ps": 8}, *windows[1:]]
            ))
            assert "XVG last time differs" in wrong_end["result"]["diagnostic"]
            recovered = await call(exact_source)
            assert recovered["status"] == "ok", recovered
            bar = await call(args | dict(method="bar", include_sample_indices=False))
            assert bar["status"] == "ok", bar
            ti = await call({
                key: value for key, value in (args | dict(method="ti", blocks=2)).items()
                if key != "include_sample_indices"
            })
            assert ti["status"] == "ok", ti
            return recovered["result"], bar["result"], ti["result"]

    result, bar, ti = asyncio.run(invoke())
    expected = pymbar.MBAR(
        np.concatenate(source_potentials, axis=1) / (300 * R_KJ_MOL_K), [6, 6, 6]
    ).compute_free_energy_differences()
    np.testing.assert_allclose(
        result["free_energy_differences_kj_mol"], expected["Delta_f"] * 300 * R_KJ_MOL_K, atol=1e-8,
    )
    np.testing.assert_allclose(
        result["uncertainty_kj_mol"], expected["dDelta_f"] * 300 * R_KJ_MOL_K, atol=1e-8,
    )
    from alchemlyb.estimators import MBAR

    reference_xvg = []
    for window in args["gromacs_dhdl_windows"]:
        reference = alchemlyb.extract_u_nk(window["path"], T=300)
        reference_xvg.append(reference.iloc[1:7].reindex(columns=[0, 0.5, 1]))
    independent = MBAR(initial_f_k=None).fit(pd.concat(reference_xvg))
    np.testing.assert_allclose(
        result["free_energy_differences_kj_mol"], independent.delta_f_ * 300 * R_KJ_MOL_K, atol=2e-6,
    )
    native = result["gromacs_dhdl"]["windows"][0]
    assert native["selected_xvg_rows"] == list(range(1, 7))
    assert native["sha256"] == hashlib.sha256(
        (tmp_path / "lambda0.dhdl.xvg").read_bytes()
    ).hexdigest()
    assert ti["delta_kj_mol"] == pytest.approx(2)
    assert [pair["state_indices"] for pair in bar["pairs"]] == [[0, 1], [1, 2]]
    for index, pair in enumerate(bar["pairs"]):
        reference = pymbar.other_estimators.bar(
            np.diff(source_potentials[index][index:index + 2], axis=0)[0] / (300 * R_KJ_MOL_K),
            -np.diff(source_potentials[index + 1][index:index + 2], axis=0)[0] / (300 * R_KJ_MOL_K),
        )
        assert pair["delta_kj_mol"] == pytest.approx(reference["Delta_f"] * 300 * R_KJ_MOL_K)
    assert result["scientific_qualification_passed"] is False


def test_native_ti_uses_signed_state_order_and_verifies_derivative(tmp_path):
    from chem_compute_md.free_energy import estimate

    states = [[1], [0.5], [0]]
    windows = []
    for state in (2, 0, 1):
        path = tmp_path / f"{state}.xvg"
        _write(path, state, states, np.zeros((3, 8)))
        windows.append(dict(path=str(path), state_index=state))
    args = dict(
        method="ti", temperature_k=300, blocks=2,
        gromacs_lambda_states=states, gromacs_dhdl_windows=windows,
    )
    result = estimate_gromacs_dhdl(args)
    assert result["delta_kj_mol"] == pytest.approx(-2)
    assert result["uncertainty"]["ci95_kj_mol"] == pytest.approx([-2, -2])
    assert result["uncertainty"]["lambda_values"] == [1, 0.5, 0]
    assert result["gromacs_dhdl"]["result_state_indices"] == [0, 1, 2]
    # Legacy means without native state indices retain the ascending convention.
    assert estimate({
        "method": "ti", "temperature_k": 300, "lambda": [1, 0.5, 0], "dudlambda_kj_mol": [1, 2, 3]
    })["delta_kj_mol"] == pytest.approx(2)

    original = path.read_text()
    for label in ("vdw-lambda", "fep-lambda = 0.1"):
        path.write_text(original.replace('fep-lambda"', label + '"'))
        with pytest.raises(ValueError, match="derivative"):
            estimate_gromacs_dhdl(args)
    # A numeric-only reader would integrate the first data column (potential energy).
    with pytest.raises(ValueError, match="gromacs_lambda_states"):
        estimate(dict(
            method="ti", temperature_k=300, gromacs_dhdl_windows=[
                {"path": w["path"], "lambda": states[w["state_index"]][0]} for w in windows
            ],
        ))


def test_dhdl_restart_keeps_lag_support_and_checks_last_saved_record(tmp_path):
    pytest.importorskip("pymbar")
    states = [[0], [0.5], [1]]
    entries = []
    for state in range(len(states)):
        entries.append(dict(
            path=str(tmp_path / f"{state}.xvg"), state_index=state,
            max_sample_gap_ps=0.001,
        ))
    args = dict(
        method="mbar", temperature_k=300, gromacs_lambda_states=states,
        gromacs_dhdl_windows=entries, gromacs_decorrelate=True,
    )

    def records(times):
        for state, row in enumerate(entries):
            values = np.random.default_rng(state).normal(size=(3, len(times)))
            _write(Path(row["path"]), state, states, values, times=times)

    times = np.arange(32) * 0.001
    records(times)
    direct = estimate_gromacs_dhdl(args)
    records(1e9 + times)
    shifted = estimate_gromacs_dhdl(args)
    for result in (direct, shifted):
        assert all(w["sampling"]["retained_sample_count"] >= 2
                   for w in result["gromacs_dhdl"]["windows"])
    np.testing.assert_allclose(
        shifted["free_energy_differences_kj_mol"], direct["free_energy_differences_kj_mol"]
    )
    ti = estimate_gromacs_dhdl(args | dict(method="ti", gromacs_decorrelate=False))
    assert ti["delta_kj_mol"] == pytest.approx(2.0)
    records(1e9 + np.delete(times, 16))
    with pytest.raises(ValueError, match="max_sample_gap_ps"):
        estimate_gromacs_dhdl(args)
    records(times / 100)
    entries[0]["expected_last_time_ps"] = 0.00032
    with pytest.raises(ValueError, match="XVG last time differs"):
        estimate_gromacs_dhdl(args)
    del entries[0]["expected_last_time_ps"]
    for row in entries:
        del row["max_sample_gap_ps"]
    records(2.**52 + np.arange(32))
    with pytest.raises(ValueError, match="precision"):
        estimate_gromacs_dhdl(args)


def test_native_replicas_unsampled_target_and_restart_failure(tmp_path):
    pytest.importorskip("pymbar")
    states = [[0, 0], [0.5, 0.5], [1, 1]]
    entries = []
    for state, replica in [(2, "a"), (0, "a"), (0, "b")]:
        values = np.random.default_rng(len(entries)).normal(size=(3, 16))
        file = tmp_path / f"{state}-{replica}.xvg"
        _write(file, state, states, values, targets=[2, 0])
        entries.append(dict(path=str(file), state_index=state, replica_id=replica))
    args = dict(
        method="mbar", temperature_k=300, gromacs_lambda_states=states,
        gromacs_dhdl_windows=entries, gromacs_unsampled_target_indices=[1],
        gromacs_decorrelate=True, include_sample_indices=True,
    )
    with pytest.raises(FreeEnergyIdentifiabilityError) as missing:
        estimate_gromacs_dhdl(args)
    assert missing.value.diagnostic["missing_target_indices"] == [1]
    for number, row in enumerate(entries):
        values = np.random.default_rng(number).normal(size=(3, 16))
        path = Path(row["path"])
        if number == 2:
            _write(path, row["state_index"], states, values, times=[*range(15), 14])
            with pytest.raises(ValueError, match="timestamps repeat"):
                estimate_gromacs_dhdl(args)
        _write(path, row["state_index"], states, values)
    result = estimate_gromacs_dhdl(args)
    assert result["target_state_indices"] == [2]
    metadata = result["gromacs_dhdl"]
    assert metadata["result_state_indices"] == [0, 2, 1]
    assert [window["replica_id"] for window in metadata["windows"]] == ["a", "b", "a"]
    assert all(window["sampling"]["retained_sample_count"] >= 2 for window in metadata["windows"])


def test_native_gromacs_scalar_compatibility_headers_and_escaped_foreign_labels(tmp_path):
    from chem_compute_md.gromacs_dhdl import read_dhdl_window

    path = tmp_path / "native.dhdl.xvg"
    path.write_text(
        "\n".join(
            [
                '@ xaxis label "Time (ps)"',
                '@ yaxis label "dH/d\\\\lambda and \\\\DeltaH (kJ/mol)"',
                '@ subtitle "T = 300 (K) lambda = 0.0000"',
                r'@ s0 legend "dH/d\lambda \lambda = 0.0000"',
                r'@ s1 legend "\DeltaH \lambda to 0.0000"',
                r'@ s2 legend "\DeltaH \lambda to 1.0000"',
                "0 2 0 3",
                "1 4 0 5",
            ]
        )
        + "\n"
    )
    window = read_dhdl_window(
        {"path": str(path), "state_index": 0},
        [(0.0,), (1.0,)],
        300,
    )
    assert window.components == ("fep-lambda",)
    assert window.derivative_kj_mol.tolist() == [2.0, 4.0]
    assert window.differences_kj_mol[0].tolist() == [0.0, 0.0]
    assert window.differences_kj_mol[1].tolist() == [3.0, 5.0]


@pytest.mark.parametrize("unit", ["(kcal/mol)", "[eV]", "J/mol", "kBT", "(kJ/mol/nm)"])
def test_native_derivative_legends_cannot_override_shared_axis(tmp_path, unit):
    states = [[0], [0.5], [1]]
    windows = []
    for i in range(3):
        path = tmp_path / f"state-{i}.xvg"
        _write(path, i, states, np.zeros((3, 8)))
        windows.append(dict(state_index=i, path=str(path)))
    spec = dict(
        method="ti", temperature_k=300, gromacs_lambda_states=states, gromacs_dhdl_windows=windows
    )
    middle = Path(windows[1]["path"])
    text = middle.read_text()
    for valid in ("(kJ/mol)", "[kJ mol^-1]"):
        middle.write_text(text.replace('fep-lambda"', f'fep-lambda {valid}"'))
        assert estimate_gromacs_dhdl(spec)["delta_kj_mol"] == pytest.approx(2)
    middle.write_text(text.replace('fep-lambda"', f'fep-lambda {unit}"'))
    with pytest.raises(ValueError, match=r"state-1.xvg.*state_index=1.*s1.*kJ/mol"):
        estimate_gromacs_dhdl(spec)
    middle.write_text(text.replace("(kJ/mol)", f"{unit} (kJ/mol)", 1))
    with pytest.raises(ValueError, match="energy axis"):
        estimate_gromacs_dhdl(spec)
