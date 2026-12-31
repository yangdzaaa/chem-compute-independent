"""Bind native DHDL analysis to the original grompp inputs, not a replayed plan alone."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence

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


def handoff(pipeline: JsonDict, collected: dict[str, str], stdout: str) -> JsonDict:
    observed = re.findall(
        r"^DHDL_INPUT ([0-9]+) ([0-9a-f]{64}) ([0-9a-f]{64})$", stdout, re.MULTILINE
    )
    return from_receipts(pipeline, collected, observed)


def from_receipts(
    pipeline: JsonDict, collected: dict[str, str], observed: Sequence[tuple[str, str, str]]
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
    empty = hashlib.sha256(b"").hexdigest()
    for replica in pipeline["replicas"]:
        seed = replica["seed"]
        tpr = collected.get(replica["production_prefix"] + ".tpr")
        mdp = source["source_mdp_sha256"]
        path = replica["dhdl_path"]
        xvg = collected.get(path)
        if (
            not tpr
            or not xvg
            or empty in (tpr, xvg)
            or [(a, b) for key, a, b in observed if key == str(seed)] != [(tpr, mdp)]
        ):
            return unavailable
        item: JsonDict = dict(
            path=path,
            state_index=source["state_index"],
            expected_sha256=xvg,
            production=dict(seed=seed, tpr_sha256=tpr, mdp_sha256=mdp),
        )
        item["production_binding_sha256"] = binding(item, states, components)
        rows.append(item)
    return dict(
        dhdl_inputs=dict(gromacs_lambda_states=states, gromacs_dhdl_windows=rows),
        dhdl_handoff_note="One sampled state only. Transfer each XVG, preserve its digest and prepend its local project subdirectory. Combine windows on the same schedule; supply temperature and choose method. A seed is provenance, not proof of independence.",
    )
