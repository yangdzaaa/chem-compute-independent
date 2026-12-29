"""Source identity and timing of resumable MD statistics."""

import json

import numpy as np
import pytest
from chem_compute_md.transport_properties import _gk_digest, einstein_helfand, green_kubo

REFS = dict(
    topology_ref="top-1", force_field_ref="ff-1", method_profile_ref="nvt", sampling_ref="series-1"
)
EXTRA = dict(trajectory_ref="trajectory-A", replica_id="seed-11")


def spec(start=0, length=16):
    return dict(
        property="viscosity",
        temperature_k=300,
        volume_nm3=8,
        observable_unit="bar",
        max_lag=4,
        time_ps=list(range(start, start + length)),
        observable=[(i % 5) - 2 for i in range(start, start + length)],
    )


@pytest.mark.parametrize("key", [*REFS, *EXTRA])
def test_stream_binds_sources_including_omission_and_recovery(key):
    prefix = spec() | REFS | EXTRA | dict(gk_stream_state={})
    state = green_kubo(prefix)["gk_stream_state"]
    original = json.dumps(state, sort_keys=True)
    follow = prefix | spec(16) | dict(gk_stream_state=state)
    for replacement in ("different", None):
        changed = follow.copy()
        if replacement is None:
            changed.pop(key)
        else:
            changed[key] = replacement
        with pytest.raises(ValueError, match=key):
            green_kubo(changed)
    result = green_kubo(follow)
    assert result["stream_samples"]["total"] == 32
    np.testing.assert_allclose(result["correlation"], green_kubo(spec(length=32))["correlation"])
    assert json.dumps(state, sort_keys=True) == original
    with pytest.raises(ValueError, match=key):
        green_kubo(
            spec(16)
            | {
                key: "new",
                "gk_stream_state": green_kubo(spec() | dict(gk_stream_state={}))["gk_stream_state"],
            }
        )


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("signature", None),
        ("signature.version", True),
        ("samples", 16.5),
        ("dt_ps", -1),
        ("last_values", []),
        ("last_values", [0.75]),
        ("products", [[False]] * 5),
        ("cadence.previous", 16),
        ("cadence.count", 12),
        ("cadence.lower", 2.0),
    ],
)
def test_reencoded_damaged_state_cannot_contaminate_later_samples(field, invalid):
    state = green_kubo(spec() | dict(gk_stream_state={}))["gk_stream_state"]
    state.pop("sha256")
    parent, _, key = field.rpartition(".")
    (state[parent] if parent else state)[key] = invalid
    state["sha256"] = _gk_digest(state)
    with pytest.raises(ValueError, match="Green-Kubo stream state"):
        green_kubo(spec(16) | dict(gk_stream_state=state))


def test_legacy_stream_cannot_retroactively_acquire_sources():
    state = green_kubo(spec() | dict(gk_stream_state={}, sampling_ref="s"))["gk_stream_state"]
    # Reproduce the version 1 receipt. It had no topology/force field signature.
    state.pop("cadence", None)
    old = (
        "property",
        "observable_unit",
        "volume_nm3",
        "temperature_k",
        "max_lag",
        "components",
        "max_sample_gap_ps",
        "sampling_ref",
    )
    state["signature"] = dict(version=1, **{k: state["signature"][k] for k in old})
    state.pop("sha256")
    state["sha256"] = _gk_digest(state)
    follow = spec(16) | dict(gk_stream_state=state, sampling_ref="s")
    with pytest.raises(ValueError, match="topology_ref"):
        green_kubo(follow | dict(topology_ref="new"))
    valid = green_kubo(follow)
    assert valid["stream_samples"]["total"] == 32
    assert valid["gk_stream_state"]["signature"]["version"] == 2
    np.testing.assert_allclose(valid["estimate"], green_kubo(spec(length=32))["estimate"])


@pytest.mark.parametrize("origin,off", [(0, 9e-6), (2.0**49, 0.25)])
def test_clock_cannot_change_at_join(origin, off):
    prefix = spec() | dict(time_ps=origin + np.arange(16), gk_stream_state={})
    state = green_kubo(prefix)["gk_stream_state"]
    follow = spec(16) | dict(gk_stream_state=state)
    bad = (
        origin + 16 + np.arange(16) * (1 + off)
        if origin == 0
        else origin + 16 + off + np.arange(16)
    )
    with pytest.raises(ValueError, match=r"uniform|adjacent|precision"):
        green_kubo(follow | dict(time_ps=bad))
    continued = green_kubo(follow | dict(time_ps=origin + 16 + np.arange(16)))
    assert continued["stream_samples"]["appended"] == 16
    assert continued["estimate"] == pytest.approx(green_kubo(spec(length=32))["estimate"])


def test_decimal_roundoff_at_join_has_same_tolerance_as_interior_sample():
    t = np.arange(32, dtype=float)
    t[16:] += 5e-8
    direct = green_kubo(spec(length=32) | dict(time_ps=t))
    prefix = green_kubo(spec() | dict(gk_stream_state={}))
    joined = green_kubo(
        spec(16) | dict(time_ps=t[16:], gk_stream_state=prefix["gk_stream_state"])
    )
    assert joined["lag_ps"] == direct["lag_ps"]
    np.testing.assert_allclose(joined["estimate"], direct["estimate"], atol=1e-16)


def test_small_intervals_and_large_origin_have_consistent_clock_and_gap_limit():
    t = 1e7 + np.arange(32) * 0.001
    first = spec() | dict(gk_stream_state={}, time_ps=t[:16], max_sample_gap_ps=0.001)
    state = green_kubo(first)["gk_stream_state"]
    second = green_kubo(
        spec(16) | dict(time_ps=t[16:], max_sample_gap_ps=0.001, gk_stream_state=state)
    )
    full = green_kubo(spec(length=32) | dict(time_ps=t, max_sample_gap_ps=0.001))
    np.testing.assert_allclose(second["estimate"], full["estimate"], rtol=1e-12)
    with pytest.raises(ValueError, match=r"gap|adjacent|uniform"):
        green_kubo(
            spec(16) | dict(time_ps=t[16:] + 0.001, max_sample_gap_ps=0.001, gk_stream_state=state)
        )


@pytest.mark.parametrize("origin", [1e7, 1e9])
def test_shifted_window_retains_exact_lag_indices_in_both_methods(origin):
    t = np.arange(32) * 0.001
    args = spec(length=len(t)) | dict(plateau_window_ps=[0.002, 0.004])
    fit = dict(
        property="viscosity",
        flux_unit="bar",
        flux=args["observable"],
        max_lag=4,
        fit_start_ps=0.002,
        fit_end_ps=0.004,
    )
    direct = green_kubo(args | dict(time_ps=t))
    shifted = green_kubo(args | dict(time_ps=t + origin))
    lag_bounds = shifted["plateau"]["lag_bounds_ps"]
    assert lag_bounds == [shifted["lag_ps"][i] for i in (2, 4)]
    prefix = green_kubo(spec() | dict(time_ps=t[:16] + origin, gk_stream_state={}))
    joined = green_kubo(
        args | spec(16) | dict(time_ps=t[16:] + origin, gk_stream_state=prefix["gk_stream_state"])
    )
    assert joined["plateau"]["lag_bounds_ps"] == lag_bounds
    assert joined["estimate"] == pytest.approx(direct["estimate"], rel=5e-6, abs=0.0)
    result = einstein_helfand(fit | dict(time_ps=t + origin))
    assert result["fit_lag_point_count"] == 3
    assert result["fit_lag_bounds_ps"] == lag_bounds
    assert result["fit_slope"] == pytest.approx(
        einstein_helfand(fit | dict(time_ps=t))["fit_slope"], rel=5e-6
    )
    with pytest.raises(ValueError, match="outside"):
        green_kubo(args | dict(time_ps=t + origin, plateau_window_ps=[0.002, 0.00401]))


def test_stream_settings_and_unresolvable_clock():
    state = green_kubo(spec() | dict(gk_stream_state={}))["gk_stream_state"]
    for key, value in dict(max_lag=3, temperature_k=310, volume_nm3=9, max_sample_gap_ps=2).items():
        with pytest.raises(ValueError, match=key):
            green_kubo(spec(16) | {"gk_stream_state": state, key: value})
    with pytest.raises(ValueError, match="bar"):
        green_kubo(spec(16) | dict(gk_stream_state=state, observable_unit="e_nm_ps"))
    with pytest.raises(ValueError, match="precision"):
        green_kubo(spec() | dict(time_ps=2.0**52 + np.arange(16)))


@pytest.mark.parametrize("unit,scale", [("ps", "1"), ("ns", "0.001"), ("fs", "1000")])
def test_colvar_restart_clock_and_cache_consistent_after_unit_conversion(tmp_path, unit, scale):
    from decimal import Decimal

    from chem_compute_md.trajectory_sources import (
        colvar_data,
        colvar_segment_cache,
        export_colvar_segment_cache,
    )

    def segment(name, indices, origin=10**9, drift=0):
        path = tmp_path / name
        rows = []
        for n in indices:
            t = Decimal(origin) + (Decimal(n) + Decimal(drift) * max(n - 16, 0)) / 1000
            rows.append(f"{t * Decimal(scale)} {n} 0\n")
        path.write_text("#! FIELDS time phi rbias\n" + "".join(rows))
        return str(path)

    first = segment("first", range(17))
    next_path = segment("second", range(16, 32))
    args = dict(
        path=first,
        continuations=[next_path],
        time_unit=unit,
        cv="phi",
        bias="rbias",
        energy_unit="kJ/mol",
    )
    cache = colvar_segment_cache({})
    result, source = colvar_data(args, cache=cache)
    assert result["samples"] == list(range(32))
    assert source["duplicates_removed"] == 1 and source["reused_segments"] == 0
    old = export_colvar_segment_cache(cache)
    _, warm = colvar_data(args, cache=colvar_segment_cache(old))
    assert warm["reused_segments"] == 2
    gap = segment("missing", range(18, 32))
    with pytest.raises(ValueError, match="gap"):
        colvar_data(args | dict(continuations=[gap]), cache=colvar_segment_cache(old))
    wrong_clock = segment("drift", range(16, 32), origin=0, drift="0.000009")
    with pytest.raises(ValueError, match=r"gap|uneven"):
        colvar_data(
            args | dict(path=segment("zero", range(17), origin=0), continuations=[wrong_clock])
        )


def test_diagnostic_clock_checks_do_not_promote_a_short_or_broken_trace():
    from chem_compute_md.sampling_diagnostics import sampling_diagnostics

    pytest.importorskip("pymbar")

    def measure(t):
        return sampling_diagnostics(
            np.column_stack([t, np.sin(np.arange(len(t)))]),
            sample_count=len(t),
            source_sha256="a" * 64,
            metadata={"xaxis": "Time (ps)"},
            legends={0: "Potential"},
        )

    assert measure(np.arange(21))["reason"] == "too_few_samples"
    for t in [np.delete(np.arange(33) * 1e-10, 15), 2.0**52 + np.arange(32)]:
        assert measure(t)["reason"] == "time_grid_not_uniform_increasing"
    shifted = measure(1e9 + np.arange(32) * 0.001)
    assert shifted["status"] == "estimated" and shifted["qualification"] == "not_evaluated"
    assert shifted["time_step"] == pytest.approx(0.001, rel=5e-6)
