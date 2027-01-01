"""Bind transferred coordinate trajectories to collected GROMACS seed receipts."""

import hashlib
import json
import re
from pathlib import Path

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
        (stage=="production" && NR==1 && $2=="r"seed"_production.tpr") ||
        (stage=="production" && NR==5 && $2=="r"seed"_production.processed.top")) {
        print "INTERFACE_INPUT",seed,stage,NR,$1}' "$stamp"; fi; done"""
    )


InputStamps = dict[tuple[int, str, int], list[str]]


def input_stamps(stdout: str) -> InputStamps:
    observed: dict[tuple[int, str, int], list[str]] = {}
    for line in stdout.splitlines():
        if match := re.fullmatch(
            r"INTERFACE_INPUT (\d+) (em|nvt|production) (\d+) ([0-9a-f]{64})", line
        ):
            key = (int(match[1]), match[2], int(match[3]))
            observed.setdefault(key, []).append(match[4])
    return observed


def handoff(
    inputs: JsonDict,
    pipeline: JsonDict,
    observed: InputStamps,
    collected: dict[str, str],
    outputs: dict[int, int | None],
    bound: dict[tuple[int, str], list[str]],
    expected_gro: str,
) -> JsonDict:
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
    if pipeline.get("fixed_box_omissions"):
        # Distinguish explicitly unavailable box quantities from transfer failures.
        result["fixed_box_omissions"] = sorted(pipeline["fixed_box_omissions"])
    profile_only = pipeline.get("collect_charge_profile") and not pipeline.get("collect_current")
    if not groups:
        if profile_only:
            result["charge_profile_exclusions"] = excluded
        return result
    result["interface_inputs"] = bind_groups(inputs, groups, collected, expected_gro, mdp)
    if profile_only:
        # Check the exact processed topology bound at grompp. Old coordinate
        # receipts predate this collection option, so the trajectory manifest
        # alone cannot authenticate the topology.
        tops = {}
        skipped = list(excluded)
        for group in groups:
            seed = group["seed"]
            top = f"r{seed}_production.processed.top"
            if top in collected and observed.get((seed, "production", 5)) == [collected[top]]:
                tops[seed] = top
            else:
                skipped.append(dict(seed=seed, reason="unverified_production_topology"))
        result["charge_profile_exclusions"] = skipped
        _profile_inputs(result, tops, collected)
    return result


def bind_groups(
    inputs: JsonDict, groups: list[JsonDict], collected: dict[str, str], expected_gro: str, mdp: str
) -> JsonDict:
    """Use one clock and digest convention for verified local and collected files."""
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
    bound_inputs = dict(
        **first, topology=inputs["topology"], step_clock=clock, step_interval=stride, expected_last_step=last
    )
    if rest:
        bound_inputs["replicas"] = rest
    return bound_inputs


def current_fragment(current: JsonDict, collected: dict[str, str]) -> JsonDict:
    """Only call for a production MDP and output set matched to this seed."""
    inputs = dict(current)
    inputs.pop("source_mdp")
    mdp_digest = inputs.pop("source_mdp_sha256")
    return dict(
        production_mdp_sha256=mdp_digest,
        trr_current=dict(
            **inputs,
            same_atom_order=True,
            expected_sha256=dict(
                coordinate=collected[inputs["coordinate"]],
                topology=collected[inputs["topology"]],
                paths=[collected[path] for path in inputs["paths"]],
            ),
        ),
    )


def charge_profile_handoff(
    interface: JsonDict, current_rows: list[JsonDict], collected: dict[str, str]
) -> None:
    """Pair each verified seed's coordinate trajectory with its own production TOP."""
    tops = {row["seed"]: row["trr_current"]["topology"] for row in current_rows}
    _profile_inputs(interface, tops, collected)


def _profile_inputs(
    interface: JsonDict, tops: dict[int, str], collected: dict[str, str]
) -> None:
    if not tops:
        return
    inputs = interface["interface_inputs"]
    fields = ("topology", "step_clock", "step_interval", "expected_last_step")
    common = {key: inputs[key] for key in fields}
    profiles = []
    for group in [inputs, *inputs.get("replicas", [])]:
        seed = group["seed"]
        top = tops.get(seed)
        if not top:
            continue
        # The current uses the final GRO. The interface binding instead
        # covers the staged initial GRO and the complete coordinate output.
        digest = collected[top]
        ref = dict(
            path=top,
            coordinate_sha256=collected[common["topology"]],
            topology_sha256=digest,
            same_atom_order=True,
        )
        profiles.append(
            dict(
                **common,
                paths=group["paths"],
                seed=seed,
                gromacs_binding=dict(group["gromacs_binding"], processed_top_sha256=digest),
                charge_profile=dict(processed_top=ref),
            )
        )
    if profiles:
        interface["charge_profile_inputs"] = profiles


def project_handoff(
    root: Path,
    pipeline: JsonDict,
    workflow: JsonDict,
    deffnm: str,
    expected_gro: str,
    identities: JsonDict,
) -> JsonDict:
    """Use verified project file identities, reading only small local stamp files."""

    def lines(name: str) -> list[str]:
        identity = identities.get(name)
        path = root / name
        if not identity or identity.get("bytes", 0) > 65536:
            return []
        try:
            if path.is_symlink() or not path.is_file():
                return []
            with path.open("rb") as stream:
                data = stream.read(65537)
            if len(data) > 65536 or hashlib.sha256(data).hexdigest() != identity["sha256"]:
                return []
            return data.decode("ascii").splitlines()
        except (OSError, UnicodeError):
            return []

    observed: InputStamps = {}
    bound: dict[tuple[int, str], list[str]] = {}
    exits: dict[int, int | None] = {}
    for line in lines(f"{deffnm}.replicas.tsv")[1:]:
        if re.fullmatch(r"[0-9]{1,10}\t[0-9]{1,3}", line):
            seed, code = map(int, line.split())
            exits[seed] = code if seed not in exits else None
    coordinate = pipeline["coordinate"]
    stamps: list[tuple[str, str, str]] = []
    for seed in pipeline["seeds"]:
        base = f"r{seed}_"
        for stage, expected in (
            ("em", {4: coordinate}),
            ("nvt", {2: base + "nvt.mdp"}),
            (
                "production",
                {
                    1: base + "production.tpr",
                    2: base + "production.mdp",
                    5: base + "production.processed.top",
                },
            ),
        ):
            records = lines(f"{base}{stage}.sha256")
            for n, line in enumerate(records, 1):
                match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
                if match and expected.get(n) == match[2]:
                    observed[(seed, stage, n)] = [match[1]]
            if (
                stage == "production"
                and len(records) == 5
                and all(re.fullmatch(r"([0-9a-f]{64})  (\S+)", text) for text in records)
            ):
                tpr = observed.get((seed, stage, 1))
                mdp = observed.get((seed, stage, 2))
                if tpr and mdp:
                    stamps.append((str(seed), tpr[0], mdp[0]))
        for line in lines(f"{base}production.trajectory.sha256"):
            if match := re.fullmatch(r"([0-9a-f]{64})  (\S+)", line):
                bound.setdefault((seed, match[2]), []).append(match[1])
    collected = {name: info["sha256"] for name, info in identities.items()}
    result = handoff(
        workflow["interface_inputs"], pipeline, observed, collected, exits, bound, expected_gro
    )
    if workflow.get("alchemical_output"):
        from .gromacs_dhdl_handoff import from_receipts

        result.update(
            from_receipts(workflow, collected, stamps, bound, result["interface_exclusions"])
        )
        if "dhdl_inputs" in result:
            result["dhdl_handoff_note"] = (
                "One sampled state only. XVG paths are relative to this collected workdir. "
                "When combining compatible schedules, keep each digest and use paths under "
                "the common project root. A seed alone does not establish independence."
            )
    if pipeline.get("collect_current"):
        current_rows, skipped = current_handoff(
            workflow, observed, collected, bound, result["interface_exclusions"]
        )
        result.update(replica_results=current_rows, current_exclusions=skipped)
        charge_profile_handoff(result, current_rows, collected)
    if pipeline.get("collect_thermo"):
        from .gromacs_thermo import collected_inputs

        rows, changed = collected_inputs(
            workflow["replicas"],
            collected,
            exits,
            bound,
            verified=True,
            exclusions=result["interface_exclusions"],
        )
        result["thermo_results"] = rows
        if changed:
            result["thermo_mdp_mismatch"] = True
    return result


def current_handoff(
    workflow: JsonDict,
    observed: InputStamps,
    collected: dict[str, str],
    bound: dict[tuple[int, str], list[str]],
    exclusions: list[JsonDict],
) -> tuple[list[JsonDict], list[JsonDict]]:
    """Apply identical pre-run topology and seed checks in both collection routes."""
    current_rows: list[JsonDict] = []
    skipped = []
    unavailable = {entry["seed"]: entry["reason"] for entry in exclusions}
    for replica in workflow["replicas"]:
        seed = replica["seed"]
        current = replica["current_plan"]
        if seed in unavailable:
            reason = unavailable[seed]
        elif not all(
            name in collected and bound.get((seed, name)) == [collected[name]]
            for name in replica["production_artifacts"]
        ):
            reason = "unverified_production_files"
        elif collected[current["source_mdp"]] != current["source_mdp_sha256"] or observed.get(
            (seed, "production", 5)
        ) != [collected[current["topology"]]]:
            reason = "unverified_production_inputs"
        else:
            current_rows.append(
                dict(seed=seed, exit_code=0, **current_fragment(current, collected))
            )
            continue
        skipped.append(dict(seed=seed, reason=reason))
    return current_rows, skipped
