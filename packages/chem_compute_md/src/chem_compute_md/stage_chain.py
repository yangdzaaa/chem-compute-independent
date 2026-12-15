"""Generate stand-alone Bash for an isolated GROMACS replica. Never execute it here."""

import math
import re
import shlex

STAGES = ("em", "nvt", "npt", "production")


def _settings(name, text):
    if not isinstance(text, str) or "\0" in text:
        raise ValueError(f"{name}: expected MDP text")
    kv = {}
    for line in text.splitlines():
        entry = line.partition(";")[0].strip()
        if not entry:
            continue
        key, sep, value = entry.partition("=")
        key = key.strip().lower().replace("_", "-")
        if not sep or key in kv or not value.strip():
            raise ValueError(f"{name}: invalid or duplicate {key}")
        kv[key] = value.strip().lower()
    if int(kv.get("nsteps", "0")) <= 0:
        raise ValueError(f"{name}: positive nsteps required")
    if name == "em":
        limit = float(kv.get("emtol", "0"))
        if (
            kv.get("integrator") not in ("steep", "cg", "l-bfgs")
            or not math.isfinite(limit)
            or limit <= 0
        ):
            raise ValueError("em: minimizer and finite positive emtol required")
        return kv
    dt = float(kv.get("dt", "0"))
    if (
        kv.get("integrator") != "md"
        or not math.isfinite(dt)
        or dt <= 0
        or kv.get("tcoupl", "no") == "no"
    ):
        raise ValueError(f"{name}: require md, dt and temperature coupling")
    if name == "nvt":
        if (
            kv.get("pcoupl", "no") != "no"
            or kv.get("gen-vel") != "yes"
            or "gen-seed" in kv
            or kv.get("continuation", "no") != "no"
        ):
            raise ValueError("nvt: generate velocities with replica seeds and disable barostat")
    elif kv.get("continuation") != "yes" or kv.get("gen-vel", "no") != "no":
        raise ValueError(f"{name}: continue velocities from checkpoint")
    if name == "npt" and kv.get("pcoupl", "no") == "no":
        raise ValueError("npt: pressure coupling required")
    if name == "production" and not any(
        0 < int(kv.get(key, "0")) <= int(kv["nsteps"]) for key in ("nstxout", "nstxout-compressed")
    ):
        raise ValueError("production: enable coordinate output within nsteps")
    return kv


def stage_plan(options, coordinate, topology):
    if not isinstance(options, dict) or set(options) - {"mdp", "resume", "seeds"}:
        raise ValueError("expected mdp, seeds and optional resume")
    mdp = options.get("mdp")
    seeds = options.get("seeds")
    resume = options.get("resume")
    if not isinstance(mdp, dict) or set(mdp) != set(STAGES):
        raise ValueError("supply em, nvt, npt, production MDP texts")
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 64
        or any(type(s) is not int or not 0 < s < 2**31 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("require 1-64 distinct positive int32 seeds")
    if resume is not None and resume not in STAGES[1:]:
        raise ValueError("resume requires a dynamics stage")
    for filename, suffix in [(coordinate, ".gro"), (topology, ".top")]:
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", filename) or not filename.endswith(
            suffix
        ):
            raise ValueError(f"expected local {suffix} basename")
    settings = {name: _settings(name, mdp[name]) for name in STAGES}
    replicas = []
    for seed in seeds:
        prefix = f"r{seed}_"
        lines = ["#!/usr/bin/env bash", "set -euo pipefail", f"test -s {topology}"]
        previous = coordinate
        for i, name in enumerate(STAGES):
            base = prefix + name
            if resume and i < STAGES.index(resume):
                continue
            run = f"gmx mdrun -s {base}.tpr -deffnm {base}"
            if name == resume:
                lines.extend([f"test -s {base}.{ext}" for ext in ("cpt", "tpr", "log")])
                run += f" -cpi {base}.cpt -append"
            else:
                source = mdp[name].rstrip() + "\n"
                if name == "nvt":
                    source += f"gen-seed = {seed}\n"
                state = f" -t {previous}.cpt" if i >= 2 else ""
                if state:
                    lines.append(f"test -s {previous}.cpt")
                gro = previous + ".gro" if i else previous
                lines.extend(
                    [
                        f"test -s {gro}",
                        f"if compgen -G '{base}.*' >/dev/null; then echo '{base}: output exists' >&2; exit 66; fi",
                        f"printf '%s' {shlex.quote(source)} > {base}.mdp",
                        f"gmx grompp -f {base}.mdp -c {gro} -r {gro} -p {topology}{state} -po {base}.processed.mdp -pp {base}.processed.top -o {base}.tpr",
                    ]
                )
            lines.extend(
                [
                    run,
                    f"test -s {base}.gro",
                    f"grep -q 'Finished mdrun' {base}.log",
                    f"if grep -Ei 'LINCS WARNING|Fatal error|constraint error|non-finite' {base}.log; then exit 68; fi",
                ]
            )
            if not i:
                lines.append(
                    "awk -v limit="
                    + str(float(settings[name]["emtol"]))
                    + r""" '/Maximum force[[:space:]]*=/ {v=$4} END {exit !(v ~ /^[0-9]+([.][0-9]*)?([Ee][+-]?[0-9]+)?$/ && v+0 < limit)}' """
                    + base
                    + ".log"
                )
            else:
                lines.append(f"test -s {base}.cpt")
                target = int(settings[name].get("init-step", 0)) + int(settings[name]["nsteps"])
                lines.append(
                    f"awk -v target={target} "
                    """'$1=="Step" && $2=="Time" {getline; last=$1} END {exit !(last ~ /^[0-9]+$/ && last+0==target)}' """
                    + base
                    + ".log || { echo INCOMPLETE_STAGE >&2; exit 69; }"
                )
            previous = base
        lines.append(f"test -s {previous}.xtc || test -s {previous}.trr")
        replicas.append(dict(seed=seed, bash="\n".join(lines) + "\n", production_prefix=previous))
    return dict(
        replicas=replicas,
        resume=resume,
        execution_performed=False,
        scientific_qualification_passed=False,
        review_required=[
            "Check processed topology, force field, atom order and charge",
            "Verify checkpoint identity, final steps, temperature, pressure and density stability before analysis",
            "Remove equilibration and compare independent replicas",
        ],
    )
