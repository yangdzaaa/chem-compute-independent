"""Read a saved closed single-site history, without propagation or interpolation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from chem_compute_core.scientific_plot import ScientificPlot


def review(path, species, window_s=None):
    raw = Path(path).read_bytes()
    saved = json.loads(raw)
    receipt = saved.get("response", saved)
    pointer = "/response" if "response" in saved else ""
    if "required_followups" in receipt:
        if receipt["status"] != "ok":
            raise ValueError("need successful kinetics receipt")
        receipt, = receipt["required_followups"]
        pointer += "/required_followups/0"
    if receipt["type"] != "closed_single_site_transient" or not receipt.get("history"):
        raise ValueError("need closed_single_site_transient history, not just an endpoint")
    steps = receipt["rates"]
    channels = {s["ts"] for s in steps}
    if not channels or len(channels) != len(steps):
        raise ValueError("need distinct channel IDs")
    if not any(species in (s["reactant"], s["product"]) for s in steps):
        raise ValueError("unknown or disconnected species")
    points, sources, brackets, zeros, unresolved = [], {}, [], [], []
    previous = None
    for i, row in enumerate(receipt["history"]):
        t, theta, flux = row["time_s"], row["coverage"], row["net_flux_per_site_s"]
        if not 0 <= t <= receipt["time_s"] or not math.isfinite(t) or (i and t <= points[-1]["x"]):
            raise ValueError("need ordered history within horizon")
        if (flux.keys() != channels or theta.keys() != receipt["initial"].keys()
                or not math.isclose(math.fsum(theta.values()), 1, abs_tol=1e-8)
                or not all(-1e-12 <= x <= 1+1e-8 for x in theta.values())):
            raise ValueError("incomplete channel or population record")
        terms = []
        for index, step in enumerate(steps):
            a, b, ts = step["reactant"], step["product"], step["ts"]
            # A target can be produced in one step and consumed in another.
            sign = int(species == b) - int(species == a)
            if not sign:
                continue
            kf, kr = step["forward_s_inv"], step["reverse_s_inv"]
            f, r = kf * theta[a], kr * theta[b]
            if not (kf >= 0 and kr >= 0 and math.isfinite(f+r) and flux[ts] == f-r):
                raise ValueError(f"inconsistent recorded flux for {ts} at {t} s")
            terms.append(dict(rate_index=index, ts=ts, forward=f, reverse=r, contribution=sign*flux[ts]))
        net = math.fsum(x["contribution"] for x in terms)
        # A floating-point cancellation screen, not a physical detection limit.
        scale = math.fsum(abs(x["forward"])+abs(x["reverse"]) for x in terms)
        pid = f"sample-{i}"
        points.append(dict(point_id=pid, x=t, y=net))
        sources[pid] = dict(history_index=i, time_s=t, coverage=theta[species],
                            terms=terms, net_per_site_s=net)
        if net == 0:
            zeros.append(t)
        elif abs(net) <= 16*math.ulp(scale):
            unresolved.append(t)
        else:
            if previous and (previous["y"] > 0) != (net > 0):
                brackets.append(dict(direction="to_consumption" if net < 0 else "to_production",
                                     left=previous, right=points[-1]))
            previous = points[-1]

    window = {}
    if window_s is not None:
        start, end = window_s
        if not start < end:
            raise ValueError("need increasing window endpoints in seconds")
        by_time = {row["time_s"]: row for row in sources.values()}
        missing = [t for t in window_s if t not in by_time]
        if missing:
            raise ValueError(f"need recorded history at {missing} s; no interpolation")
        first, last = by_time[start], by_time[end]
        # One closed pool: signed accumulation is a state difference, even
        # when a channel reverses between sparse observations.
        window["inventory_window"] = dict(
            start=first, end=last, basis="closed_single_site_coverage_difference",
            net_change_per_site=last["coverage"] - first["coverage"], net_change_unit="per_site",
        )

    source = dict(source_sha256=hashlib.sha256(raw).hexdigest(),
                  source_ref=dict(file=Path(path).name, pointer=pointer),
                  analysis_input_identity=dict(network={k: receipt[k] for k in
                      ("initial", "temperature_k", "rates", "type")}),
                  data_note="Signed sum into target; sampled flux, not yield or lifetime. No interpolation.",
                  point_sources=sources)
    # Keep every sample editable; zoom only the axes when a change is bracketed.
    x_axis, y_axis = dict(label="Time", unit="s"), dict(label="Net formation per site", unit="s⁻¹")
    focus = next((b for b in brackets if b["direction"] == "to_consumption"), None)
    if focus:
        lo, hi = focus["left"]["x"], focus["right"]["x"]
        # Five major ticks put both sampled times and zero flux on tick marks.
        pad = (hi - lo) / 2
        x_axis["bounds"] = (lo - pad, hi + pad)
        limit = 1.2 * max(abs(p["y"]) for p in points if lo <= p["x"] <= hi)
        y_axis["bounds"] = (-limit, limit)
    doc = ScientificPlot(
        figure_id="closed-net-formation", kind="scatter", x_axis=x_axis, y_axis=y_axis,
        title=f"{species} | closed network at {receipt['temperature_k']} K | samples only",
        style=dict(show_legend=False), guides=[dict(guide_id="zero", axis="y", value=0)],
        datasets=[dict(dataset_id="net", label=species, x_unit="s", y_unit="s⁻¹", points=points,
                       style=dict(marker="circle", marker_hollow=False), source=source)])
    return dict(species=species, unit="per_site_s", sign_change_brackets=brackets,
                sampled_zero_s=zeros, roundoff_unresolved_s=unresolved,
                document=doc.model_dump(mode="json"), **window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt")
    parser.add_argument("species")
    parser.add_argument("--window-s", type=float, nargs=2, metavar=("START", "END"),
                        help="net population change per site between two recorded samples")
    args = parser.parse_args()
    try:
        print(json.dumps(review(args.receipt, args.species, args.window_s), ensure_ascii=False, allow_nan=False))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        parser.error(f"check closed kinetics receipt: {exc}")
