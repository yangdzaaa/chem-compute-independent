"""Read-only timing for verified file plan and VASP collection calls (not parsing).

From tools/mcp use transfer_timeline({"a": first["transfer_summary"],
"b": retry["transfer_summary"]}, dependencies={"a": [], "b": ["a"]}).
Only declare edges known to the caller. Use all empty lists for independent
calls; omit dependencies if unknown. Include only calls needed for the delivery.
"""

from graphlib import CycleError, TopologicalSorter
from math import fsum
from sys import float_info
from uuid import uuid4

# Monotonic timestamps from other sessions need not have a comparable origin.
_CLOCK_ID = uuid4().hex


def collection_timing(start, stop):
    return dict(
        elapsed_seconds=stop - start,
        collection_interval=dict(
            clock_id=_CLOCK_ID,
            call_id=uuid4().hex,
            start_s=start,
            end_s=stop,
        ),
    )


def transfer_timeline(summaries, *, dependencies=None):
    """Count each whole call once, including its internal retries and probes."""
    from chem_compute_campaign.result_cost import execution_wall_time

    if not summaries:
        raise ValueError("collection_summaries_required")
    result = dict(
        scope="supplied_collection_calls_only",
        cumulative_s=None,
        elapsed_s=None,
        busy_union_s=None,
        critical_path_s=None,
    )
    rows = {}
    seen = set()
    clocks = set()
    for name, summary in summaries.items():
        span = summary.get("collection_interval")
        if not span:
            return dict(result, unavailable="missing_collection_interval")
        if not isinstance(span, dict) or not isinstance(name, str) or not name:
            raise ValueError("invalid_collection_interval")
        start, end = span.get("start_s"), span.get("end_s")
        if (
            not all(
                type(t) in (float, int) and -float_info.max <= t <= float_info.max
                for t in (start, end, summary.get("elapsed_seconds"))
            )
            or end < start
            or end - start != summary.get("elapsed_seconds")
            or not all(isinstance(span.get(k), str) and span[k] for k in ("call_id", "clock_id"))
        ):
            raise ValueError("invalid_collection_interval")
        if span["call_id"] in seen:
            raise ValueError("repeated_collection_receipt")
        seen.add(span["call_id"])
        clocks.add(span["clock_id"])
        rows[name] = dict(execution_started_s=start, execution_stopped_s=end)
    if len(clocks) != 1:
        return dict(
            result,
            cumulative_s=fsum(s["elapsed_seconds"] for s in summaries.values()),
            unavailable="incomparable_collection_clocks",
        )
    result.update(execution_wall_time(list(rows.values()), window_complete=True)["observed"])
    if len(rows) == 1:
        return dict(result, unavailable="single_collection_call")
    if not isinstance(dependencies, dict) or dependencies.keys() != rows.keys():
        return dict(result, unavailable="collection_dependencies_incomplete")
    if any(
        not isinstance(parents, list) or any(not isinstance(p, str) or p not in rows for p in parents)
        for parents in dependencies.values()
    ):
        raise ValueError("invalid_collection_dependencies")
    # Longest declared finish-to-start chain. Do not charge gaps between
    # calls, or infer ordering from disjoint intervals or matching filenames.
    lengths, previous = {}, {}
    try:
        for name in TopologicalSorter(dependencies).static_order():
            parents = dependencies[name]
            if any(
                rows[p]["execution_stopped_s"] > rows[name]["execution_started_s"] for p in parents
            ):
                raise ValueError("collection_dependency_overlaps")
            previous[name] = max(parents, key=lengths.get, default=None)
            lengths[name] = summaries[name]["elapsed_seconds"] + lengths.get(previous[name], 0)
    except CycleError as exc:
        raise ValueError("cyclic_collection_dependencies") from exc
    last = max(lengths, key=lengths.get)
    path = []
    while last is not None:
        path.append(last)
        last = previous[last]
    return dict(result, critical_path_s=lengths[path[0]], critical_path=path[::-1])
