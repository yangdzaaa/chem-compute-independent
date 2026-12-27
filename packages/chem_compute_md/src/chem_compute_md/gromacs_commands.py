"""Render existing GROMACS scheduler and analysis scripts from validated plans."""

from __future__ import annotations

import posixpath

from chem_compute_core.runtime_support import REMOTE_PROJECT_ROOT, JsonDict, quote_linux
from chem_compute_core.slurm_queue import CLEAR_SLURM_DEPENDENCY_ENV

from chem_compute_md.rdf_profile import GromacsRdfParameters


def _gromacs_submit_command(plan: JsonDict) -> str:
    if plan.get("pipeline") or plan.get("lammps"):
        return _pipeline_submit_command(plan)
    workdir = str(plan["remote_workdir"])
    tpr_path = str(plan["tpr_path"])
    resources = dict(plan["resources"])
    dhdl_name = f"{plan['deffnm']}.dhdl.xvg"
    writes_dhdl = dhdl_name in plan.get("artifact_names", ())
    protected = [
        str(plan["deffnm"]) + suffix
        for suffix in (".log", ".edr", ".xtc", ".trr", ".gro", ".cpt", "_prev.cpt", ".tng")
    ]
    if writes_dhdl:
        protected.append(dhdl_name)
    output_guard = [
        f"{{ test ! -e {quote_linux(name)} && test ! -L {quote_linux(name)}; }} || {{ echo EXISTING_OUTPUT >&2; exit 66; }}"
        for name in protected
    ]
    identity_guard = (
        [
            f"printf '%s  %s\\n' {quote_linux(plan['expected_tpr_sha256'])} {quote_linux(tpr_path)} | sha256sum --status -c - || {{ echo PREPARED_INPUT_CHANGED >&2; exit 67; }}"
        ]
        if plan.get("expected_tpr_sha256")
        else []
    )
    path_guard = [
        f"resolved_root=$(readlink -f -- {quote_linux(plan.get('remote_root') or REMOTE_PROJECT_ROOT)})",
        f"resolved_workdir=$(readlink -f -- {quote_linux(workdir)})",
        'case "$resolved_workdir" in "$resolved_root"/*) ;; *) exit 64 ;; esac',
        f"resolved_tpr=$(readlink -f -- {quote_linux(tpr_path)})",
        'case "$resolved_tpr" in "$resolved_workdir"/*) ;; *) exit 64 ;; esac',
    ]
    script_lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={plan['job_name']}",
        f"#SBATCH --nodes={resources['nodes']}",
        *(["#SBATCH --exclusive"] if resources.get("exclusive") is True else []),
        *(["#SBATCH --ntasks=1"] if resources["nodes"] == 1 else []),
        *([f"#SBATCH --nodelist={resources['nodelist']}"] if resources.get("nodelist") else []),
        f"#SBATCH --cpus-per-task={resources['cpus_per_task']}",
        f"#SBATCH --time={resources['walltime']}",
        f"#SBATCH --output={plan['deffnm']}.slurm.out",
        f"#SBATCH --error={plan['deffnm']}.slurm.err",
        "set -euo pipefail",
        *path_guard,
        f"cd -- {quote_linux(workdir)}",
        *output_guard,
        f"test ! -L {quote_linux(tpr_path)}",
        f"printf '%s  %s\\n' CHEM_TPR_SHA256_PLACEHOLDER {quote_linux(tpr_path)} | sha256sum --status -c -",
        f"module load {plan['module']}",
        f"export OMP_NUM_THREADS={resources['cpus_per_task']}",
        f"test -s {quote_linux(tpr_path)}",
        f"{quote_linux(str(plan['executable']))} mdrun -s {quote_linux(tpr_path)} "
        f"-deffnm {quote_linux(str(plan['deffnm']))}"
        + (f" -dhdl {quote_linux(dhdl_name)}" if writes_dhdl else ""),
        *([f"test -s {quote_linux(dhdl_name)}"] if writes_dhdl else []),
        "",
    ]
    if resources.get("partition"):
        script_lines.insert(3, f"#SBATCH --partition={resources['partition']}")
    if resources.get("mem"):
        script_lines.insert(3, f"#SBATCH --mem={resources['mem']}")
    script = "\n".join(script_lines)
    immediate = " --immediate" if resources.get("immediate") else ""
    return "\n".join(
        [
            "set -euo pipefail",
            f"cd {quote_linux(workdir)}",
            *path_guard,
            f"test -s {quote_linux(tpr_path)}",
            f"test ! -L {quote_linux(tpr_path)}",
            *identity_guard,
            *output_guard,
            *[
                f"{{ test ! -e {quote_linux(str(plan['deffnm']) + suffix)} && test ! -L {quote_linux(str(plan['deffnm']) + suffix)}; }} || exit 66"
                for suffix in (".slurm.out", ".slurm.err")
            ],
            "mkdir -- .chem-compute-gromacs-submit.lock || { echo SUBMISSION_ALREADY_ATTEMPTED >&2; exit 65; }",
            f"printf '%s\\n' {quote_linux(plan['deffnm'])} > .chem-compute-gromacs-submit.lock/deffnm",
            f"expected_tpr_sha256=$(sha256sum -- {quote_linux(tpr_path)} | cut -d ' ' -f 1)",
            "script_path=$(mktemp --tmpdir=. .chem-compute-gromacs.XXXXXX.sbatch)",
            "trap 'rm -f -- \"$script_path\"' EXIT",
            "cat > \"$script_path\" <<'SBATCH_SCRIPT'",
            script,
            "SBATCH_SCRIPT",
            'sed -i "s/CHEM_TPR_SHA256_PLACEHOLDER/$expected_tpr_sha256/g" "$script_path"',
            CLEAR_SLURM_DEPENDENCY_ENV,
            f'job_id=$(sbatch{immediate} --parsable --chdir={quote_linux(workdir)} "$script_path")',
            'printf "%s\\n" "$job_id" > .chem-compute-gromacs-submit.lock/job-id',
            'printf "JOB_ID=%s\\n" "$job_id"',
        ]
    )


def _pipeline_submit_command(plan: JsonDict) -> str:
    workdir = quote_linux(plan["remote_workdir"])
    root = quote_linux(plan["remote_root"])
    prefix = plan["deffnm"]
    resources = plan["resources"]
    engine = plan.get("md_engine", "gromacs")
    lammps = plan.get("lammps")
    guard = [
        f"resolved_root=$(readlink -f -- {root})",
        f"resolved_workdir=$(readlink -f -- {workdir})",
        'case "$resolved_workdir" in "$resolved_root"/*) ;; *) exit 64 ;; esac',
        f"cd -- {workdir}",
    ]
    for name, digest in sorted(plan["input_digests"].items()):
        path = quote_linux(name)
        guard.extend(
            [
                f"test -f {path} && test -s {path} && test ! -L {path} || exit 64",
                f"printf '%s  %s\\n' {digest} {path} | sha256sum --status -c - "
                "|| { echo PIPELINE_INPUT_CHANGED >&2; exit 67; }",
            ]
        )
    manifest = f"{prefix}.replicas.tsv"
    protected = (
        list(plan["artifact_names"])
        if lammps
        else [manifest, f"{prefix}.slurm.out", f"{prefix}.slurm.err"]
    )
    script = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={plan['job_name']}",
        f"#SBATCH --nodes={resources['nodes']}",
        *(["#SBATCH --exclusive"] if resources.get("exclusive") is True else []),
        "#SBATCH --ntasks=1",
        f"#SBATCH --cpus-per-task={resources['cpus_per_task']}",
        f"#SBATCH --time={resources['walltime']}",
        f"#SBATCH --output={prefix}.slurm.out",
        f"#SBATCH --error={prefix}.slurm.err",
    ]
    for key in ("partition", "mem", "nodelist"):
        if resources.get(key):
            script.append(f"#SBATCH --{key}={resources[key]}")
    script.extend(
        [
            "set -euo pipefail",
            *guard,
            "exec 9< .",
            "flock -n -x 9 || { echo PIPELINE_ALREADY_RUNNING >&2; exit 65; }",
            f"module load {quote_linux(plan['module'])}",
            f"export OMP_NUM_THREADS={resources['cpus_per_task']}",
        ]
    )
    if lammps:
        for name in lammps["outputs"]:
            if name not in {"stdout", "stderr"}:
                path = quote_linux(name)
                script.append(f"test ! -e {path} && test ! -L {path} || exit 66")
        script.append(
            f"srun --ntasks=1 {quote_linux(plan['executable'])} "
            f"-in {quote_linux(lammps['input_file'])} -log log.lammps"
        )
    else:
        script.extend(
            [
                "(set -o noclobber && printf 'seed\\texit_code\\n' > " + manifest + ")",
                f'gmx() {{ command {quote_linux(plan["executable"])} "$@"; }}',
                "export -f gmx",
                "failed=0",
            ]
        )
        for replica in plan["pipeline"]["replicas"]:
            script.extend(
                [
                    "code=0",
                    f"bash -c {quote_linux(replica['bash'])} || code=$?",
                    f"printf '%s\\t%s\\n' {replica['seed']} \"$code\" >> {manifest}",
                    "if (( code )); then failed=1; fi",
                ]
            )
        script.append('exit "$failed"')
    immediate = " --immediate" if resources.get("immediate") else ""
    lock = f".chem-compute-{engine}-{prefix}.submit"
    return "\n".join(
        [
            "set -euo pipefail",
            *guard,
            *(
                f"test ! -e {quote_linux(file)} && test ! -L {quote_linux(file)} || exit 66"
                for file in protected
            ),
            f"mkdir -- {lock} || {{ echo SUBMISSION_ALREADY_ATTEMPTED >&2; exit 65; }}",
            f"script_path=$(mktemp --tmpdir=. .chem-compute-{engine}.XXXXXX.sbatch)",
            "trap 'rm -f -- \"$script_path\"' EXIT",
            f"printf '%s\\n' {quote_linux(chr(10).join(script))} > \"$script_path\"",
            CLEAR_SLURM_DEPENDENCY_ENV,
            f'job_id=$(sbatch{immediate} --parsable --chdir={workdir} "$script_path")',
            f'printf "%s\\n" "$job_id" > {lock}/job-id',
            'printf "JOB_ID=%s\\n" "$job_id"',
        ]
    )


def _gromacs_analysis_command(plan: JsonDict) -> str:
    workdir = str(plan["remote_workdir"])
    source = str(plan["analysis_source_path"])
    analysis_dir = str(plan.get("analysis_dir") or workdir)
    output = posixpath.join(analysis_dir, str(plan["analysis_output_name"]))
    executable = quote_linux(str(plan["executable"]))
    selection = quote_linux(str(plan["analysis_selection"]))
    index_path = plan.get("analysis_index_path")
    analysis_kind = str(plan["analysis_kind"])
    lines = [
        "set -euo pipefail",
        f"cd {quote_linux(workdir)}",
        f"resolved_root=$(readlink -f -- {quote_linux(plan.get('remote_root') or REMOTE_PROJECT_ROOT)})",
        f"resolved_workdir=$(readlink -f -- {quote_linux(workdir)})",
        'case "$resolved_workdir" in "$resolved_root"|"$resolved_root"/*) ;; *) exit 64 ;; esac',
        f"resolved_source=$(readlink -f -- {quote_linux(source)})",
        'case "$resolved_source" in "$resolved_workdir"/*) ;; *) exit 64 ;; esac',
        f"test -s {quote_linux(source)}",
        f"test ! -L {quote_linux(output)}",
        f"mkdir -p -- {quote_linux(analysis_dir)}",
        f'test "$(readlink -f -- {quote_linux(analysis_dir)})" = {quote_linux(analysis_dir)}',
        f"cd -- {quote_linux(analysis_dir)}",
        "analysis_temporary=$(mktemp -d /tmp/chem-gromacs-analysis.XXXXXXXX)",
        "trap 'rm -rf -- \"$analysis_temporary\"' EXIT",
        'analysis_output="$analysis_temporary/result.xvg"',
    ]
    if plan.get("runtime_prefix"):
        lines.extend(
            [
                f"resolved_runtime=$(readlink -f -- {quote_linux(plan['runtime_prefix'])})",
                'test -d "$resolved_runtime"',
                'case "$resolved_runtime" in "$resolved_root"|"$resolved_root"/*) ;; *) exit 64 ;; esac',
                'resolved_bin=$(readlink -f -- "$resolved_runtime/bin")',
                'case "$resolved_bin" in "$resolved_runtime"/*) ;; *) exit 64 ;; esac',
                f'resolved_executable=$(readlink -f -- "$resolved_bin"/{executable})',
                'case "$resolved_executable" in "$resolved_runtime"/*) ;; *) exit 64 ;; esac',
                'test -f "$resolved_executable" && test -x "$resolved_executable"',
            ]
        )
        executable = '"$resolved_executable"'
    else:
        lines.append(f"module load {plan['module']}")
    if analysis_kind == "msd":
        lines.extend(
            [
                f"msd_version=$({executable} --version | awk '/^GROMACS version:/ {{print $3}}')",
                "printf 'CHEM_MD_MSD_VERSION %s\\n' \"$msd_version\"",
                'if ! [[ "$msd_version" =~ ^20[0-9]{2}(\\.[0-9]+)+(-conda_forge)?$ ]] || '
                "(( ${msd_version%%.*} < 2025 )); then "
                "echo 'MSD requires a stable GROMACS 2025+ release; older versions round frame times and have known lag-bin errors.' >&2; exit 66; fi",
            ]
        )
    if index_path:
        lines.extend(
            [
                f"resolved_index=$(readlink -f -- {quote_linux(str(index_path))})",
                'case "$resolved_index" in "$resolved_workdir"/*) ;; *) exit 64 ;; esac',
                f"test -s {quote_linux(str(index_path))}",
            ]
        )
    if analysis_kind in {"msd", "rdf"}:
        tpr = quote_linux(str(plan["tpr_path"]))
        lines.extend(
            [
                f"resolved_tpr=$(readlink -f -- {tpr})",
                'case "$resolved_tpr" in "$resolved_workdir"/*) ;; *) exit 64 ;; esac',
                f"test -s {tpr}",
            ]
        )
    if analysis_kind == "energy":
        command = (
            f"printf '%s\\n' {selection} | {executable} energy"
            ' -f "$resolved_source" -o "$analysis_output" -xvg xmgrace'
        )
        for flag, field in (("-b", "analysis_start_ps"), ("-e", "analysis_end_ps")):
            if field in plan:
                command += f" {flag} {plan[field]}"
    elif analysis_kind == "rdf":
        params = plan["rdf_parameters"]
        command = (
            f'{executable} rdf -f "$resolved_source"'
            ' -s "$resolved_tpr" -o "$analysis_output" -xvg xmgrace'
            f" -ref {quote_linux(GromacsRdfParameters.group_expression(params['analysis_reference']))}"
            f" -sel {quote_linux(GromacsRdfParameters.group_expression(params['analysis_selection']))}"
            f" -bin {params['rdf_bin_width_nm']} -rmax {params['rdf_max_radius_nm']}"
            f" -b {params['analysis_start_ps']} -e {params['analysis_end_ps']} -tu ps"
            " -norm rdf -selrpos atom -seltype atom -pbc -rmpbc -noxy -surf no -cut 0"
            + (" -excl" if params["rdf_use_exclusions"] else " -noexcl")
        )
        if index_path:
            command += ' -n "$resolved_index"'
    else:
        params = plan["msd_parameters"]
        command = (
            f'{executable} msd -f "$resolved_source" -s "$resolved_tpr"'
            ' -o "$analysis_output" -xvg xmgrace'
            f" -sel {quote_linux(GromacsRdfParameters.group_expression(params['analysis_selection']))}"
            f" -b {params['analysis_start_ps']} -e {params['analysis_end_ps']} -tu ps"
            f" -trestart {params['msd_restart_ps']} -maxtau {params['msd_max_lag_ps']}"
            f" -beginfit {params['msd_fit_start_ps']} -endfit {params['msd_fit_end_ps']}"
            " -selrpos atom -seltype atom -pbc -rmpbc -type unused -lateral unused"
        )
        if index_path:
            command += ' -n "$resolved_index"'
    inputs = {"source": source}
    if analysis_kind in {"msd", "rdf"}:
        inputs["tpr"] = str(plan["tpr_path"])
    if index_path:
        inputs["index"] = str(index_path)
    # Pin resolved paths, inspect metadata around each streaming hash and around
    # the analysis. This detects ordinary replacement/growth; it is not a lock
    # or an immutable snapshot and does not prove scheduler/job ownership.
    before_lines = []
    after_lines = []
    for role, path in inputs.items():
        resolved = f'"$resolved_{role}"'
        stamp = f"stat -Lc '%d:%i:%s:%y:%z' -- {resolved}"
        before_lines.extend(
            [
                f"{role}_stamp=$({stamp})",
                f"{role}_hash=$(sha256sum < {resolved})",
                f"{role}_hash=${{{role}_hash%% *}}",
                f'test "${role}_stamp" = "$({stamp})"',
                f"{role}_bytes=$(stat -Lc '%s' -- {resolved})",
                f'printf \'CHEM_MD_INPUT before {role} %s %s\\n\' "${role}_hash" "${role}_bytes"',
            ]
        )
        after_lines.extend(
            [
                f'test {resolved} = "$(readlink -f -- {quote_linux(path)})"',
                f'test "${role}_stamp" = "$({stamp})"',
                f"{role}_after_hash=$(sha256sum < {resolved})",
                f"{role}_after_hash=${{{role}_after_hash%% *}}",
                f'test "${role}_hash" = "${role}_after_hash"',
                f'test "${role}_stamp" = "$({stamp})"',
                f'printf \'CHEM_MD_INPUT after {role} %s %s\\n\' "${role}_after_hash" "${role}_bytes"',
            ]
        )
    lines.extend(before_lines)
    lines.extend(
        [
            command,
            *after_lines,
            'test -s "$analysis_output" && test -f "$analysis_output" && test ! -L "$analysis_output" '
            '|| { echo ANALYSIS_OUTPUT_EMPTY_OR_INVALID >&2; exit 65; }',
            f"if [ -e {quote_linux(output)} ] || [ -L {quote_linux(output)} ]; then "
            f"test ! -L {quote_linux(output)} && test -f {quote_linux(output)} && "
            f'cmp -s -- "$analysis_output" {quote_linux(output)} || '
            "{ echo ANALYSIS_OUTPUT_CONTENT_CONFLICT >&2; exit 65; }; "
            f'else mv -n -- "$analysis_output" {quote_linux(output)}; '
            'test ! -e "$analysis_output" || { echo ANALYSIS_OUTPUT_CONTENT_CONFLICT >&2; exit 65; }; fi',
            f"if [ -f {quote_linux(output)} ] && [ ! -L {quote_linux(output)} ]; then "
            f"sha256sum {quote_linux(str(plan['analysis_output_name']))}; "
            f"else printf 'MISSING %s\\n' {quote_linux(str(plan['analysis_output_name']))}; fi",
        ]
    )
    return "bash -lc " + quote_linux("\n".join(lines))
