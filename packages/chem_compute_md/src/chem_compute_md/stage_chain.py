"""Generate stand-alone Bash for an isolated GROMACS replica. Never execute it here."""

import hashlib
import math
import re
import shlex
from collections.abc import Iterator
from itertools import pairwise
from typing import Any

STAGES = ("em", "nvt", "npt", "production")
_AFTER = {f"after_{stage}": stage for stage in STAGES[:-1]}
_PREPARED = "confirmed_unstarted_production"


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
        if not sep or not key or key in kv:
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
    comm_mode = kv.get("comm-mode")
    if comm_mode in {"none", "no"}:
        raise ValueError(
            f"{name}: comm-mode={comm_mode} triggers a GROMACS grompp warning; "
            "use linear or angular unless center-of-mass removal is explicitly justified"
        )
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
    if kv.get("pcoupl") == "berendsen":
        raise ValueError(
            f"{name}: pcoupl=Berendsen triggers a GROMACS grompp warning; "
            "use C-rescale or Parrinello-Rahman"
        )
    return kv


def _timing(settings):
    timing = {}
    for stage in STAGES[1:]:
        mdp = settings[stage]
        start = int(mdp.get("init-step", 0))
        end = start + int(mdp["nsteps"])
        dt = float(mdp["dt"])
        tinit = float(mdp.get("tinit", 0))
        times = [tinit + step * dt for step in (start, end)]
        if start < 0 or not all(math.isfinite(time) for time in times):
            raise ValueError(f"{stage}: invalid stage step or time origin")
        timing[stage] = dict(
            start_step=start, end_step=end, start_ps=times[0], end_ps=times[1], dt_ps=dt
        )
    return timing


def _trajectory(mdp, timing):
    steps = timing["end_step"] - timing["start_step"]
    xtc = int(mdp.get("nstxout-compressed", "0"))
    trr = int(mdp.get("nstxout", "0"))
    compressed_groups = mdp.get("compressed-x-grps", "")
    if 0 < xtc <= steps and compressed_groups in ("", "system"):
        suffix, interval = "xtc", xtc
    elif 0 < trr <= steps:
        suffix, interval = "trr", trr
        if any(int(mdp.get(key, "0")) % trr for key in ("nstvout", "nstfout")):
            raise ValueError(
                "production: TRR velocities and forces must align with coordinate output"
            )
    else:
        raise ValueError(
            "production: enable full-system XTC or TRR coordinate output within nsteps"
        )
    # GROMACS v2022.2 mdlib/trajectory_writing.cpp uses do_per_step for both
    # MDOF_X and MDOF_X_COMPRESSED. The final configuration is separate.
    start, final = timing["start_step"], timing["end_step"]
    contract = dict(
        step_interval=interval,
        expected_last_step=final - final % interval,
        step_clock=dict(
            first_step=start + (-start) % interval,
            dt_ps=timing["dt_ps"],
            origin_ps=float(mdp.get("tinit", 0)),
            max_step_gap=interval,
        ),
    )
    return suffix, interval, contract


def _current_clock(mdp: dict[str, str], start: int, end: int) -> dict[str, int | float]:
    """Every TRR record must carry measured velocities, not necessarily coordinates."""
    interval = int(mdp.get("nstvout", "0"))
    if interval <= 0 or any(
        int(mdp.get(field, "0")) < 0 or int(mdp.get(field, "0")) % interval
        for field in ("nstxout", "nstfout")
    ):
        raise ValueError(
            "production: collect_current requires nstvout > 0; nstxout and nstfout "
            "must be zero or multiples of nstvout"
        )
    if (
        mdp.get("pcoupl", "no") != "no"
        or any(
            any(float(value) != 0 for value in mdp.get(field, "").split())
            for field in ("deform", "accelerate", "cos-acceleration")
        )
        or any(
            (float((mdp.get(f"electric-field-{axis}") or "0").split()[0]) != 0) for axis in "xyz"
        )
        or mdp.get("free-energy", "no") != "no"
        or mdp.get("pull", "no") != "no"
        or mdp.get("awh", "no") != "no"
    ):
        raise ValueError("production: collect_current needs fixed-cell unbiased production")
    first, last = start + (-start) % interval, end - end % interval
    if not 16 <= 1 + (last - first) // interval <= 250000:
        raise ValueError("production: collect_current needs 16-250000 velocity records")
    return dict(
        first_step=first,
        max_step_gap=interval,
        dt_ps=float(mdp["dt"]),
        origin_ps=float(mdp.get("tinit", 0)),
    )


def _production_dhdl(mdp):
    if mdp.get("free-energy") != "yes" or mdp.get("separate-dhdl-file", "yes") != "yes":
        return None
    keys = (
        "fep-lambdas", "mass-lambdas", "coul-lambdas", "vdw-lambdas",
        "bonded-lambdas", "restraint-lambdas", "temperature-lambdas",
    )
    schedule = {key: list(map(float, mdp[key].split())) for key in keys if mdp.get(key)}
    if not schedule:
        return None
    if (
        float(mdp.get("init-lambda", -1)) >= 0
        or float(mdp.get("delta-lambda", 0)) != 0
        or mdp.get("simulated-tempering", "no") != "no"
        or mdp.get("awh", "no") != "no"
    ):
        return None
    if "temperature-lambdas" in schedule or "mass-lambdas" in schedule:
        # Retain normal execution for ensembles requiring extra reduced-energy terms.
        return None
    # Only promise an XVG when the production deck gives its cadence explicitly.
    if "nstdhdl" not in mdp or int(mdp["nstdhdl"]) <= 0:
        return None
    stride = int(mdp["nstdhdl"])
    counts = {len(values) for values in schedule.values()}
    state = int(mdp.get("init-lambda-state", -1))
    if len(counts) != 1 or not 0 <= state < len(next(iter(schedule.values()))):
        raise ValueError("production: lambda schedules must share a length and contain init-lambda-state")
    if any(not all(math.isfinite(x) and 0 <= x <= 1 for x in values) for values in schedule.values()):
        raise ValueError("production: lambda schedule values must be finite within [0, 1]")
    neighbors = int(mdp.get("calc-lambda-neighbors", 1))
    if neighbors < -1:
        raise ValueError("production: calc-lambda-neighbors must be -1 or nonnegative")
    return dict(
        state_index=state, lambda_schedule=schedule, sample_stride_steps=stride,
        calc_lambda_neighbors=neighbors,
        derivatives_requested=mdp.get("dhdl-derivatives", "yes") == "yes",
    )


def _checks(base, checks, *, replay=False):
    if replay and checks:
        # A stricter check on a completed stage must not overwrite its original XVG.
        yield "("
        yield 'check_dir=$(mktemp -d .md-check.XXXXXXXX)'
        yield """trap 'rm -f -- "$check_dir"/*.xvg; rmdir -- "$check_dir"' EXIT"""
    for term, bounds in checks.items():
        if (
            term not in ("Density", "Pressure", "Temperature")
            or not isinstance(bounds, list)
            or len(bounds) != 4
        ):
            raise ValueError(
                "expected Temperature, Pressure or Density and [low, high, max_half_drift, tail_count]"
            )
        low, high, drift, count = bounds
        if (
            not all(type(v) in (float, int) and math.isfinite(v) for v in bounds)
            or low >= high
            or drift < 0
            or type(count) is not int
            or count < 4
            or count % 2
        ):
            raise ValueError("invalid equilibrium bounds or even tail count required")
        output = ('"$check_dir"/' if replay else "") + f"{base}.{term}.xvg"
        # Pass the complete selection before starting the reader. A process
        # exiting early must report its own status, not a pipefail from printf.
        yield f"gmx energy -f {base}.edr -xvg none -o {output} <<< $'{term}\\n0'"
        yield (
            f"assessment=$(tail -n {count} {output} | awk -v n={count} -v lo={low} -v hi={high} -v tol={drift} "
            f"-v metric={base}_{term} "
            r"""'function number(v) {return v ~ /^[-+]?[0-9]+([.][0-9]*)?([Ee][-+]?[0-9]+)?$/}
            NF!=2 || !number($1) || !number($2) || (NR>1 && $1+0<=previous) {bad=1}
            {previous=$1+0; if (NR<=n/2) a+=$2; else b+=$2}
            END {
                if (bad) {print metric "_INVALID_SAMPLES"; exit 1}
                if (NR!=n) {
                    print metric "_INSUFFICIENT_SAMPLES",NR,"of",n
                    exit 1
                }
                m=(a+b)/n; d=2*(b-a)/n; print "mean",m,"half drift",d;
                if (m<lo || m>hi || d>tol || d< -tol) {
                    print metric "_UNSTABLE"; exit 1
                }
            }') || { echo "$assessment" >&2; exit 70; }
            echo "$assessment" """
        )
    if replay and checks:
        yield ")"


def _thermo_exports(
    base: str, sources: list[str], exports: dict[str, str], retry: bool, requested: list[str]
) -> Iterator[str]:
    """Bind the production inputs before gmx energy; promote each complete XVG once."""
    state = f"{base}.thermo-pending"
    stamp = f"{state}/sources.sha256"
    final = f"{base}.trajectory.sha256"
    yield f"test ! -e {final} && test ! -L {final} || exit 66"
    yield f"for src in {' '.join(sources)}; do"
    yield 'test -f "$src" && test -s "$src" && test ! -L "$src" || exit 67'
    yield "done"
    # The prefix becomes the unmodified production manifest. Bind the
    # complete export selection and both stage receipts to this retry.
    check = (
        f"(sha256sum {' '.join(sources)} {base}.sha256 {base}.restart.sha256 "
        f"&& echo {' '.join(requested)})"
    )
    if retry:
        yield f"test -d {state} && test ! -L {state} && test -f {stamp} && test ! -L {stamp} || exit 67"
        yield f"{check} | cmp - {stamp} || {{ echo THERMO_SOURCE_MISMATCH >&2; exit 67; }}"
    else:
        yield f"mkdir -m 700 -- {state}"
        yield f"{check} > {stamp}"
    # Stage the XVG and checksum as a directory, then publish the file.
    # A stop between these operations leaves a verified output for retry.
    yield f"prod={base}; pending={state}"
    yield f"for metric in {' '.join(exports)}; do"
    yield r"""out="$prod.$metric.xvg"
part="$pending/$metric"
if ! test -e "$part"; then
    test ! -L "$part" && test ! -e "$out" && test ! -L "$out" || exit 66
    (
        scratch=$(mktemp -d "$pending/.partial.XXXXXXXX")
        trap 'rm -f -- "$scratch/$out" "$scratch/digest"; rmdir -- "$scratch"' EXIT
        gmx energy -f "$prod.edr" -o "$scratch/$out" -xvg xmgrace <<< "$metric"$'\n0'
        (cd "$scratch"; test -f "$out" && test -s "$out" && test ! -L "$out" || exit 67
         sha256sum "$out" > digest)
        mv -T -- "$scratch" "$part"
        trap - EXIT
    )
fi
test -d "$part" && test ! -L "$part" && test -f "$part/digest" && test ! -L "$part/digest" || exit 67
if ! test -e "$out"; then
    test -f "$part/$out" && test ! -L "$part/$out" || exit 67
    mv -nT -- "$part/$out" "$out"
fi
test -f "$out" && test -s "$out" && test ! -L "$out" || exit 67
sha256sum "$out" | cmp - "$part/digest" || { echo THERMO_OUTPUT_MISMATCH >&2; exit 67; }
done"""
    if len(requested) != len(exports):
        # An old XTC/TRR must still belong to the original EDR after extraction.
        yield f"{check} | cmp - {stamp} || {{ echo THERMO_SOURCE_MISMATCH >&2; exit 67; }}"


def _unavailable_terms(mdp, terms):
    # GROMACS 2025.2 mdlib/energyoutput.cpp registers Volume and Density only
    # for inputrecDynamicBox (mdtypes/inputrec.cpp). For integrator=md this
    # means pressure coupling or non-zero box deformation.
    missing = sorted({"Density", "Volume"}.intersection(terms))
    if not missing or mdp.get("pcoupl", "no") != "no":
        return []
    if any(float(rate) != 0 for rate in mdp.get("deform", "").split()):
        return []
    return missing


def _check_energy_terms(stage, mdp, terms):
    missing = _unavailable_terms(mdp, terms)
    if not missing:
        return
    raise ValueError(
        f"{stage}: fixed-box GROMACS EDR has no {', '.join(missing)}; "
        "select Temperature or Pressure here and use the NPT stage for box observables"
    )


def stage_plan(options, coordinate, topology, *, inspect_existing=False) -> dict[str, Any]:
    if not isinstance(options, dict) or set(options) - {
        "mdp",
        "resume",
        "seeds",
        "equilibration",
        "plumed",
        "production_max_hours",
        "collect_current",
        "collect_charge_profile",
        "collect_thermo",
        "fixed_box_omissions",
        "require_contiguous_time",
    }:
        raise ValueError("expected mdp, seeds and optional resume")
    mdp = options.get("mdp")
    seeds = options.get("seeds")
    resume = options.get("resume")
    max_hours = options.get("production_max_hours")
    if "production_max_hours" in options and (
        type(max_hours) not in (float, int) or not 0 < max_hours < math.inf
    ):
        raise ValueError("production_max_hours must be a finite positive number")
    checks = options.get("equilibration", {})
    if (
        not isinstance(checks, dict)
        or set(checks) - {"nvt", "npt"}
        or not all(isinstance(v, dict) and v for v in checks.values())
    ):
        raise ValueError("equilibration requires nvt or npt metrics")
    if not isinstance(mdp, dict) or set(mdp) != set(STAGES):
        raise ValueError("supply em, nvt, npt, production MDP texts")
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 64
        or any(type(s) is not int or not 0 < s < 2**31 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("require 1-64 distinct positive int32 seeds")
    if isinstance(resume, dict):
        if (
            not resume
            or set(resume) - set(map(str, seeds))
            or any(v not in (*STAGES[1:], *_AFTER, _PREPARED, "complete", "thermo") for v in resume.values())
        ):
            raise ValueError("resume maps seeds to dynamics stages, after_em/nvt/npt, confirmed_unstarted_production, complete or thermo")
    elif resume is not None and resume not in (*STAGES[1:], *_AFTER, _PREPARED):
        raise ValueError("resume requires a dynamics stage, after_em, after_nvt, after_npt or confirmed_unstarted_production")
    for filename, suffix in [(coordinate, ".gro"), (topology, ".top")]:
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", filename) or not filename.endswith(
            suffix
        ):
            raise ValueError(f"expected local {suffix} basename")
    settings = {name: _settings(name, mdp[name]) for name in STAGES}
    timing = _timing(settings)
    continuous = options.get("require_contiguous_time", False)
    if type(continuous) is not bool:
        raise ValueError("require_contiguous_time must be boolean")
    if continuous:
        for earlier, later in pairwise(STAGES[1:]):
            before, after = timing[earlier], timing[later]
            if before["end_step"] != after["start_step"] or not math.isclose(
                before["end_ps"], after["start_ps"], rel_tol=0, abs_tol=1e-8
            ):
                raise ValueError(
                    f"{later}: init-step and tinit must continue {earlier} step and time"
                )
    suffix, interval, contract = _trajectory(settings["production"], timing["production"])
    dhdl = _production_dhdl(settings["production"])
    plumed = options.get("plumed")
    thermo = options.get("collect_thermo", [])
    if "collect_thermo" in options and (
        not isinstance(thermo, list)
        or not thermo
        or any(t not in ("Temperature", "Pressure", "Density", "Volume") for t in thermo)
        or len(set(thermo)) != len(thermo)
        or int(settings["production"].get("nstenergy", "1")) <= 0
    ):
        raise ValueError("collect_thermo needs distinct named observables and production energy output")
    requested = sorted(thermo)
    omissions = options.get("fixed_box_omissions")
    if "fixed_box_omissions" in options:
        # Never infer consent to drop a term, run a missing seed, or change
        # the selection bound into the interrupted job's original receipt.
        if (
            not isinstance(omissions, list)
            or not omissions
            or any(t not in ("Density", "Volume") for t in omissions)
            or sorted(omissions) != _unavailable_terms(settings["production"], requested)
            or len(omissions) == len(requested)
            or not isinstance(resume, dict)
            or any(resume.get(str(seed)) != "thermo" for seed in seeds)
        ):
            raise ValueError(
                "fixed_box_omissions requires thermo resume for every seed, exactly the "
                "unavailable fixed-box terms and at least one retained observable"
            )
        thermo = [term for term in requested if term not in omissions]
    # Older jobs may have completed dynamics before a missing export failed.
    # Keep their original artifact lists available for status and collection.
    if not inspect_existing:
        for stage, terms in checks.items():
            _check_energy_terms(stage, settings[stage], terms)
        _check_energy_terms("production", settings["production"], thermo)
    profile = options.get("collect_charge_profile", False)
    if type(profile) is not bool or (
        profile and settings["production"].get("free-energy", "no") != "no"
    ):
        raise ValueError("collect_charge_profile requires a boolean and non-alchemical production")
    collect_current = options.get("collect_current", False)
    if type(collect_current) is not bool or (collect_current and plumed is not None):
        raise ValueError(
            "collect_current requires a boolean and unbiased production without PLUMED"
        )
    if collect_current:
        stage = timing["production"]
        clock = _current_clock(settings["production"], stage["start_step"], stage["end_step"])
        velocity_step = int(clock["max_step_gap"])
        last_velocity = stage["end_step"] - stage["end_step"] % velocity_step
    production_digest = hashlib.sha256((mdp["production"].rstrip() + "\n").encode()).hexdigest()
    if dhdl and plumed is None and set(settings["production"].get("annealing", "no").split()) == {"no"}:
        dhdl["source_mdp_sha256"] = production_digest
    plumed_file = None
    plumed_outputs = []
    if plumed is not None:
        if (
            len(seeds) != 1
            or not isinstance(plumed, dict)
            or set(plumed) != {"input_file", "outputs"}
        ):
            raise ValueError(
                "PLUMED production requires one seed per workspace and declared output names"
            )
        plumed_file = plumed["input_file"]
        plumed_outputs = plumed["outputs"]
        if (
            not isinstance(plumed_file, str)
            or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.dat", plumed_file)
            or ".." in plumed_file
            or plumed_outputs not in (["COLVAR"], ["COLVAR", "HILLS"])
        ):
            raise ValueError(
                "PLUMED requires a .dat basename and outputs COLVAR or COLVAR and HILLS"
            )
    replicas = []
    for seed in seeds:
        restart = resume.get(str(seed)) if isinstance(resume, dict) else resume
        retry_thermo = restart == "thermo"
        if retry_thermo:
            if not thermo:
                raise ValueError("thermo resume requires the original collect_thermo selection")
            restart = "complete"  # Verify all stages without launching mdrun.
        # A completed boundary is not an interrupted dynamics stage. Validate
        # its original products and prepare the next TPR without re-running it.
        prepared = restart == _PREPARED
        boundary = "npt" if prepared else _AFTER.get(restart)
        if boundary:
            restart = boundary
        prefix = f"r{seed}_"
        production_base = prefix + "production"
        dhdl_path = f"{production_base}.dhdl.xvg" if dhdl else None
        lines = ["#!/usr/bin/env bash", "set -euo pipefail", f"test -s {topology}"]
        for i, name in enumerate(STAGES):
            base = prefix + name
            previous = prefix + STAGES[i - 1] if i else None
            gro = f"{previous}.gro" if previous else coordinate
            run = f"gmx mdrun -s {base}.tpr -deffnm {base}"
            if name == "production" and max_hours is not None:
                run += f" -maxh {max_hours}"
            if name == "production" and dhdl_path:
                run += f" -dhdl {dhdl_path}"
            production_plumed = plumed_file if name == "production" else None
            if production_plumed:
                run += f" -plumed {production_plumed}"
            source = mdp[name].rstrip() + "\n"
            if name == "nvt":
                source += f"gen-seed = {seed}\n"
            input_hashes = (
                f"sha256sum {base}.tpr {base}.mdp {topology} {gro} {base}.processed.top"
                + (f" {production_plumed}" if production_plumed else "")
            )
            restart_files = f"sha256sum {base}.cpt {base}.log {base}.tpr {base}.edr"
            # Checking a manifest's own file list can validate a different
            # replica. Reconstruct the exact names for this seed and stage.
            verify_restart = (
                f"test ! -L {base}.restart.sha256 && {restart_files} | cmp - {base}.restart.sha256 "
                f"|| {{ echo {base}_RESTART_MISMATCH >&2; exit {67 if name == restart else 1}; }}"
            )
            if prepared or restart == "complete" or (restart and i <= STAGES.index(restart)):
                lines.append(f"printf '%s' {shlex.quote(source)} | cmp - {base}.mdp")
                lines.append(
                    f"test ! -L {base}.sha256 && {input_hashes} | cmp - {base}.sha256 "
                    f"|| {{ echo {base}_INPUT_MISMATCH >&2; exit 1; }}"
                )
            handoff = f"sha256sum {base}.sha256 {base}.gro {base}.log"
            if i:
                handoff += f" {base}.restart.sha256"
            if restart == "complete" or name == boundary or (restart and i < STAGES.index(restart)):
                if i:
                    lines.append(verify_restart)
                if name == boundary:
                    lines.append(
                        f"test ! -L {base}.handoff.sha256 && test ! -L {base}.gro && "
                        f"{handoff} | cmp - {base}.handoff.sha256 "
                        f"|| {{ echo {base}_HANDOFF_MISMATCH >&2; exit 67; }}"
                    )
                lines.append(f"grep -qx '{name}:checks_passed' {prefix}stages.log")
                lines.extend(_checks(base, checks.get(name, {}), replay=True))
                continue
            if prepared:
                # NPT handoff and the exact production input receipt passed above.
                # This first launch is neither grompp nor a checkpoint restart.
                lines.extend([
                    f"test -f {prefix}stages.log && test ! -L {prefix}stages.log",
                    f"awk '/^production:/ {{exit 66}} END {{if ($0!=\"npt:checks_passed\") exit 66}}' {prefix}stages.log",
                    f"for file in {base}.* {base}_* '#{base}.'*; do",
                    '  if [[ ! -e "$file" && ! -L "$file" ]]; then continue; fi',
                    '  case "$file" in',
                    f"    {base}.tpr|{base}.mdp|{base}.processed.top|{base}.processed.mdp|{base}.sha256)",
                    '      test -f "$file" && test -s "$file" && test ! -L "$file" || exit 67 ;;',
                    '    *) echo "production: output exists: $file" >&2; exit 66 ;;',
                    "  esac",
                    "done",
                ])
                for output in plumed_outputs:
                    lines.append(f"test ! -e {output} && test ! -L {output} || exit 66")
                # Claim once even if two retries passed the read-only checks together.
                lines.append(f"mkdir {base}.launch-claim || exit 66")
            elif name == restart:
                lines.extend([f"test -s {base}.{ext}" for ext in ("cpt", "tpr", "log")])
                if name == "production" and dhdl_path:
                    lines.extend(
                        [
                            f"test -s {dhdl_path} && test ! -L {dhdl_path}",
                            f"dhdl_bytes_before=$(wc -c < {dhdl_path})",
                            'test "$dhdl_bytes_before" -gt 0',
                        ]
                    )
                lines.append(
                    f"if test -e {base}.restart.sha256 || test -L {base}.restart.sha256; then "
                    f"{verify_restart}; mv {base}.restart.sha256 {base}.prior.sha256; fi"
                )
                run += f" -cpi {base}.cpt -append"
            else:
                # Mirror the fresh-stage compgen guard during planning.
                # Reusing a prior output as input must not cost three stages
                # before production discovers the name collision.
                for supplied in (coordinate, topology, plumed_file):
                    if supplied and supplied.startswith(f"{base}."):
                        raise ValueError(
                            f"{supplied} conflicts with reserved stage outputs {base}.*; "
                            "rename the staged input before starting a new run"
                        )
                state = f" -t {previous}.cpt" if i >= 2 else ""
                if state:
                    lines.append(f"test -s {previous}.cpt")
                if production_plumed:
                    lines.append(f"test -s {production_plumed} && test ! -L {production_plumed}")
                    for output in plumed_outputs:
                        lines.append(f"test ! -e {output} && test ! -L {output} || exit 66")
                lines.extend(
                    [
                        f"test -s {gro}",
                        f"if compgen -G '{base}.*' >/dev/null; then echo '{base}: output exists' >&2; exit 66; fi",
                        # GROMACS can copy NaN coordinates into a valid-looking TPR.
                        # Check only GRO numeric fields; atom names and titles are opaque.
                        "LC_ALL=C awk 'NR==2 {n=$1+3} NR>=3 && NR<=n {"
                        "v=(NR==n ? $0 : substr($0,21)); "
                        "if (tolower(v) ~ /nan|inf/) {print FILENAME, NR; exit 1} "
                        "if (NR==n) exit}' "
                        f"{gro} >&2 || {{ echo {base}_INVALID_GRO_NUMBERS >&2; exit 67; }}",
                        f"printf '%s' {shlex.quote(source)} > {base}.mdp",
                        f"gmx grompp -f {base}.mdp -c {gro} -r {gro} -p {topology}{state} -po {base}.processed.mdp -pp {base}.processed.top -o {base}.tpr",
                        f"{input_hashes} > {base}.sha256",
                    ]
                )
            lines.extend(
                [
                    f"echo {name}:running >> {prefix}stages.log",
                    run,
                    *(
                        [f"{restart_files} > {base}.restart.sha256"]
                        if i
                        else []
                    ),
                    f"grep -q 'Finished mdrun' {base}.log",
                    f"if grep -Ei 'LINCS WARNING|Fatal error|constraint error|non-finite' {base}.log; then exit 68; fi",
                ]
            )
            if name == restart and name == "production" and dhdl_path:
                lines.extend(
                    [
                        f"test -s {dhdl_path} && test ! -L {dhdl_path}",
                        f"dhdl_bytes_after=$(wc -c < {dhdl_path})",
                        'test "$dhdl_bytes_after" -ge "$dhdl_bytes_before" || { echo DHDL_TRUNCATED_ON_RESUME >&2; exit 71; }',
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
                target, end_time = timing[name]["end_step"], timing[name]["end_ps"]
                lines.append(
                    f"awk -v target={target} -v end_ps={end_time} "
                    r"""'$1=="Step" && $2=="Time" {getline; last=$1; ps=$2} END {exit !(last ~ /^[0-9]+$/ && last+0==target && ps ~ /^[-+]?[0-9]+([.][0-9]*)?([Ee][+-]?[0-9]+)?$/ && (ps-end_ps)^2<=1e-10)}' """
                    + base
                    + ".log || { echo INCOMPLETE_STAGE >&2; exit 69; }"
                )
                lines.extend(_checks(base, checks.get(name, {})))
            # mdrun -maxh may save a clean checkpoint without a final GRO.
            # Report the short stage (69) before testing the final structure.
            lines.append(f"test -s {base}.gro")
            if name != "production":
                lines.extend(
                    [
                        f"test ! -L {base}.gro && test ! -L {base}.handoff.sha256 || exit 67",
                        f"{handoff} > {base}.handoff.sha256",
                    ]
                )
            lines.append(f"echo {name}:checks_passed >> {prefix}stages.log")
        # The final GRO may be later than the last saved TRR/XTC frame. A
        # successful replay needs both, even for a previously completed seed.
        artifacts = [f"{production_base}.{suffix}", *plumed_outputs]
        if dhdl_path:
            artifacts.append(dhdl_path)
        artifacts.append(f"{production_base}.gro")
        current = {}
        if collect_current:
            # Do not bind a processed TOP replaced after grompp to measured
            # velocities. The production input receipt already covers it.
            lines.append(
                f"test ! -L {production_base}.sha256 && {input_hashes} | cmp - {production_base}.sha256 "
                "|| { echo CURRENT_INPUT_MISMATCH >&2; exit 67; }"
            )
            velocity_file = f"{production_base}.trr"
            processed = f"{production_base}.processed.top"
            deck = f"{production_base}.mdp"
            if velocity_file not in artifacts:
                artifacts.append(velocity_file)
            artifacts.extend([processed, deck])
            current["current_plan"] = dict(
                coordinate=f"{production_base}.gro",
                topology=processed,
                paths=[velocity_file],
                step_clock=clock,
                step_interval=velocity_step,
                expected_last_step=last_velocity,
                source_mdp=deck,
                source_mdp_sha256=production_digest,
            )
        if thermo:
            # One unit per Grace axis. A completed replica only verifies
            # existing exports; never regenerate a missing file on replay.
            edr = f"{production_base}.edr"
            deck = f"{production_base}.mdp"
            exports = {term: f"{production_base}.{term}.xvg" for term in sorted(thermo)}
            artifacts.extend(name for name in (edr, deck) if name not in artifacts)
            if restart != "complete" or retry_thermo:
                lines.extend(
                    _thermo_exports(production_base, artifacts, exports, retry_thermo, requested)
                )
                # Reject an EDR or input deck changed during export.
                lines.extend([verify_restart, f"{input_hashes} | cmp - {production_base}.sha256"])
            artifacts.extend(exports.values())
            current["thermo_plan"] = dict(
                source_edr=edr,
                source_mdp=deck,
                source_mdp_sha256=production_digest,
                exports=exports,
                **({"fixed_box_omissions": sorted(omissions)} if omissions else {}),
            )
        manifest = f"{production_base}.trajectory.sha256"
        if not thermo or (restart == "complete" and not retry_thermo):
            lines.extend(
                f"test -f {name} && test -s {name} && test ! -L {name} || exit 67" for name in artifacts
            )
        lines.append(f"test ! -L {manifest}")
        hashes = f"sha256sum {' '.join(artifacts)}"
        if thermo and (restart != "complete" or retry_thermo):
            state = f"{production_base}.thermo-pending"
            receipts = " ".join(f"{state}/{term}/digest" for term in exports)
            lines.extend(
                [
                    f"ready=$(mktemp {state}/.ready.XXXXXXXX)",
                    f'head -n {len(artifacts) - len(exports)} {state}/sources.sha256 > "$ready"',
                    f'sha256sum {" ".join(exports.values())} >> "$ready"',
                    f'cat {receipts} | cmp - <(tail -n {len(exports)} "$ready") || exit 67',
                    f'ln -T -- "$ready" {manifest}',
                    'rm -f -- "$ready"',
                ]
            )
            # Preserve the failed job's original source receipt in place.
            if not omissions:
                lines.append(f"mv -T -- {state}/sources.sha256 {state}/published.sha256")
        elif restart == "complete":
            lines.append(f"test -f {manifest}")
            lines.append(
                f"{hashes} | cmp - {manifest} || "
                "{ echo PRODUCTION_ARTIFACT_MISMATCH >&2; exit 67; }"
            )
        else:
            lines.append(f"{hashes} > {manifest}")
        replicas.append(
            dict(
                seed=seed, bash="\n".join(lines) + "\n", production_prefix=production_base,
                production_artifacts=artifacts,
                # Collection only: grompp already wrote the production TOP
                # and pinned it in the pre-run stamp, even for XTC-only jobs.
                **({"charge_profile_top": f"{production_base}.processed.top"} if profile else {}),
                **current,
                **({"dhdl_path": dhdl_path} if dhdl_path else {}),
            )
        )
    production = settings["production"]
    groups = [dict(paths=[r["production_prefix"] + "." + suffix], seed=r["seed"]) for r in replicas]
    inputs = dict(
        **groups[0],
        topology=coordinate,
        **contract,
    )
    if len(groups) > 1:
        inputs["replicas"] = groups[1:]
    return dict(
        interface_inputs=inputs,
        frame_interval_ps=interval * float(production["dt"]),
        stage_timing=timing,
        requested_contiguous_time=continuous,
        replicas=replicas,
        resume=resume,
        **({"production_max_hours": max_hours} if max_hours is not None else {}),
        equilibration_checks=checks,
        **({"plumed": plumed} if plumed else {}),
        **({"alchemical_output": dhdl} if dhdl else {}),
        execution_performed=False,
        scientific_qualification_passed=False,
        review_required=[
            "Check processed topology, force field, atom order and charge",
            "Verify checkpoint identity, final steps, temperature, pressure and density stability before analysis",
            "Remove equilibration and compare independent replicas",
        ],
    )
