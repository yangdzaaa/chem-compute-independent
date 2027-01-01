"""Bind native DHDL analysis to the original grompp inputs, not a replayed plan alone."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

from chem_compute_core.runtime_support import JsonDict, quote_linux


def input_observation(replica: JsonDict) -> str:
    """Inspect the non-PLUMED five-file pre-run stamp without following paths in it."""
    base = replica["production_prefix"]
    stamp = quote_linux(base + ".sha256")
    return (
        f"if [ -f {stamp} ] && [ ! -L {stamp} ]; then "
        f"awk -v seed={replica['seed']} -v base={quote_linux(base)} "
        """'NF!=2 || length($1)!=64 || $1!~/^[a-f0-9]+$/ {bad=1}
        NR==1 && $2==base".tpr" {tpr=$1}
        NR==2 && $2==base".mdp" {mdp=$1}
        END {if (!bad && NR==5 && tpr!="" && mdp!="") print "DHDL_INPUT",seed,tpr,mdp}' """
        f"{stamp}; fi"
    )


def binding(window: JsonDict, states: Sequence[Sequence[float]], components: Sequence[str]) -> str:
    """Pin state order and component names across independently collected workspaces."""
    fields = [
        window["state_index"],
        window["expected_sha256"],
        [list(map(float, row)) for row in states],
        components,
        window["production"],
    ]
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def handoff(
    pipeline: JsonDict,
    collected: dict[str, str],
    stdout: str,
    bound: dict[tuple[int, str], list[str]],
    exclusions: list[JsonDict],
) -> JsonDict:
    observed = re.findall(
        r"^DHDL_INPUT ([0-9]+) ([0-9a-f]{64}) ([0-9a-f]{64})$", stdout, re.MULTILINE
    )
    return from_receipts(pipeline, collected, observed, bound, exclusions)


def from_receipts(
    pipeline: JsonDict,
    collected: dict[str, str],
    observed: Sequence[tuple[str, str, str]],
    bound: dict[tuple[int, str], list[str]],
    exclusions: list[JsonDict],
) -> JsonDict:
    source = pipeline["alchemical_output"]
    unavailable = dict(
        dhdl_handoff_note="No verified fixed-state DHDL handoff. Check production MDP, TPR, outputs and input receipts separately."
    )
    if not source.get("source_mdp_sha256"):
        return unavailable
    schedule = source["lambda_schedule"]
    components = [key.removesuffix("s") for key in schedule]
    states = [list(row) for row in zip(*schedule.values(), strict=True)]
    if not 2 <= len(states) <= 128 or len({tuple(s) for s in states}) != len(states):
        return unavailable
    rows = []
    unavailable_seeds = {entry["seed"]: entry["reason"] for entry in exclusions}
    skipped: list[JsonDict] = []
    empty = hashlib.sha256(b"").hexdigest()
    for replica in pipeline["replicas"]:
        seed = replica["seed"]
        tpr = collected.get(replica["production_prefix"] + ".tpr")
        mdp = source["source_mdp_sha256"]
        path = replica["dhdl_path"]
        xvg = collected.get(path)
        if seed in unavailable_seeds:
            skipped.append(dict(seed=seed, reason=unavailable_seeds[seed]))
            continue
        if not xvg or xvg == empty or bound.get((seed, path)) != [xvg]:
            skipped.append(dict(seed=seed, reason="unverified_dhdl_file"))
            continue
        if (
            not tpr
            or tpr == empty
            or [(a, b) for key, a, b in observed if key == str(seed)] != [(tpr, mdp)]
        ):
            skipped.append(dict(seed=seed, reason="unverified_dhdl_inputs"))
            continue
        if any(
            name not in collected or bound.get((seed, name)) != [collected[name]]
            for name in replica["production_artifacts"]
        ):
            skipped.append(dict(seed=seed, reason="unverified_production_files"))
            continue
        item: JsonDict = dict(
            path=path,
            state_index=source["state_index"],
            expected_sha256=xvg,
            production=dict(seed=seed, tpr_sha256=tpr, mdp_sha256=mdp),
        )
        item["production_binding_sha256"] = binding(item, states, components)
        rows.append(item)
    if not rows:
        return dict(unavailable, dhdl_exclusions=skipped)
    inputs: JsonDict = dict(gromacs_lambda_states=states, gromacs_dhdl_windows=rows)
    if skipped:
        inputs["excluded_seeds"] = skipped
    return dict(
        dhdl_inputs=inputs,
        dhdl_handoff_note="One sampled state only. Transfer each XVG, preserve its digest and prepend its local project subdirectory. Combine windows on the same schedule; supply temperature and choose method. A seed is provenance, not proof of independence.",
    )


def combine_collections(entries: list[JsonDict]) -> JsonDict:
    """Resolve one measured seed per collected state. Never infer independence."""
    states = entries[0]["dhdl_inputs"]["gromacs_lambda_states"]
    windows = []
    skipped: list[JsonDict] = []
    seen = set()
    for entry in entries:
        inputs = entry["dhdl_inputs"]
        if inputs["gromacs_lambda_states"] != states:
            raise ValueError("DHDL collections have different ordered lambda schedules")
        members = inputs["gromacs_dhdl_windows"]
        if len({r["state_index"] for r in members}) != 1:
            raise ValueError("each DHDL collection must be a single sampled state")
        excluded = inputs.get("excluded_seeds", [])
        if excluded:
            if "seed" not in entry:
                raise ValueError("partial DHDL collection: explicitly choose an available seed")
            if {r["seed"] for r in excluded}.intersection(r["production"]["seed"] for r in members):
                raise ValueError("a DHDL seed cannot be both available and excluded")
            skipped.extend(dict(state_index=members[0]["state_index"], **row) for row in excluded)
        if "seed" in entry:
            members = [r for r in members if r["production"]["seed"] == entry["seed"]]
        if len(members) != 1:
            raise ValueError(
                "choose one available seed per state; repeated MBAR windows require explicit replica_id and independent sampling"
            )
        row = members[0]
        if row["state_index"] in seen:
            raise ValueError(
                "repeated collected state; use explicit replica_id windows for independent MBAR repeats"
            )
        seen.add(row["state_index"])
        if Path(row["path"]).name != row["path"] or "/" in row["path"] or "\\" in row["path"]:
            raise ValueError("use the original collected DHDL filename and separate workdir")
        selection = {
            key: entry[key]
            for key in ("time_range_ps", "max_sample_gap_ps", "expected_last_time_ps")
            if key in entry
        }
        windows.append(dict(row, path=str(Path(entry["workdir"]) / row["path"]), **selection))
    return dict(gromacs_lambda_states=states, gromacs_dhdl_windows=windows, dhdl_exclusions=skipped)
