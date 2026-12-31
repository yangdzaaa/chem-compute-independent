"""Bind transferred coordinate trajectories to collected GROMACS seed receipts."""

import hashlib
import json
import re

from chem_compute_core.runtime_support import JsonDict, quote_linux


def inspect_inputs(seed: int, coordinate: str) -> str:
    """Read only the expected stamp rows, not paths listed by a manifest."""
    prefix = f"r{seed}_"
    return (
        f"for stage in em nvt production; do stamp={prefix}${{stage}}.sha256; "
        'if [ -f "$stamp" ] && [ ! -L "$stamp" ]; then '
        f'awk -v seed={seed} -v gro={quote_linux(coordinate)} -v stage="$stage" '
        """'NF==2 && length($1)==64 && $1~/^[0-9a-f]+$/ &&
        ((stage=="em" && NR==4 && $2==gro) ||
        (stage!="em" && NR==2 && $2=="r"seed"_"stage".mdp") ||
        (stage=="production" && NR==1 && $2=="r"seed"_production.tpr")) {
        print "INTERFACE_INPUT",seed,stage,NR,$1}' "$stamp"; fi; done"""
    )


def handoff(
    inputs: JsonDict,
    pipeline: JsonDict,
    stdout: str,
    collected: dict[str, str],
    outputs: dict[int, int | None],
    bound: dict[tuple[int, str], list[str]],
    expected_gro: str,
) -> JsonDict:
    observed: dict[tuple[int, str, int], list[str]] = {}
    for line in stdout.splitlines():
        if match := re.fullmatch(
            r"INTERFACE_INPUT (\d+) (em|nvt|production) (\d+) ([0-9a-f]{64})", line
        ):
            key = (int(match[1]), match[2], int(match[3]))
            observed.setdefault(key, []).append(match[4])
    groups = []
    excluded = []
    deck = pipeline["mdp"]
    mdp = hashlib.sha256((deck["production"].rstrip() + "\n").encode()).hexdigest()
    gro = inputs["topology"]
    for item in [inputs, *inputs.get("replicas", [])]:
        seed = item["seed"]
        name = item["paths"][0]
        nvt = hashlib.sha256((deck["nvt"].rstrip() + f"\ngen-seed = {seed}\n").encode()).hexdigest()
        tpr = f"r{seed}_production.tpr"
        if outputs.get(seed) != 0:
            reason = "incomplete_seed"
        elif collected.get(gro) != expected_gro or observed.get((seed, "em", 4)) != [expected_gro]:
            reason = "unverified_input_gro"
        elif observed.get((seed, "nvt", 2)) != [nvt] or observed.get((seed, "production", 2)) != [
            mdp
        ]:
            reason = "unverified_seed_or_production_mdp"
        elif tpr not in collected or observed.get((seed, "production", 1)) != [collected[tpr]]:
            reason = "unverified_production_tpr"
        elif name not in collected or bound.get((seed, name)) != [collected[name]]:
            reason = "unverified_trajectory"
        else:
            groups.append(dict(seed=seed, paths=[name]))
            continue
        excluded.append(dict(seed=seed, reason=reason))
    result: JsonDict = dict(interface_exclusions=excluded)
    if not groups:
        return result
    from .trajectory_sources import interface_trajectory_digest

    # A collection identifier, not evidence of independence or equilibration.
    ensemble = hashlib.sha256(
        json.dumps(
            [
                expected_gro,
                mdp,
                [(g["seed"], collected[f"r{g['seed']}_production.tpr"]) for g in groups],
            ]
        ).encode()
    ).hexdigest()
    clock = inputs["step_clock"]
    last = inputs["expected_last_step"]
    stride = inputs["step_interval"]
    for group in groups:
        segments = [collected[group["paths"][0]]]
        group["gromacs_binding"] = dict(
            ensemble_sha256=ensemble,
            segments_sha256=segments,
            last_step=last,
            trajectory_sha256=interface_trajectory_digest(
                group["seed"],
                clock,
                stride,
                last,
                expected_gro,
                segments,
                ensemble,
                None,
                engine="gromacs",
            ),
        )
    first, *rest = groups
    result["interface_inputs"] = dict(
        **first, topology=gro, step_clock=clock, step_interval=stride, expected_last_step=last
    )
    if rest:
        result["interface_inputs"]["replicas"] = rest
    return result
