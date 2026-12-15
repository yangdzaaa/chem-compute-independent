Critical baseline fields:

```text
method, basis, job_type, charge, multiplicity, %nprocshared, %mem, %chk
```

Task-family additions:

| Family | Additional reasons |
|---|---|
| `opt` | optimizer settings, SCF settings |
| `freq` | frequency purpose, temperature policy, scale-factor policy |
| `opt_freq` | optimizer, frequency, SCF, thermal correction policy |
| `td` | TD settings and state count |
| `irc` | direction, step size, max points |
| `scan` | coordinate choice and `ModRedundant` section |

## Monitoring Rule

Use scheduler state for ordinary status requests. Diagnose Gaussian progress or termination with bounded log evidence when requested or when monitor events indicate a problem:

- `remote_gaussian_status`
- `remote_gaussian_tail_log`
- `remote_gaussian_progress`
- checkpoint/fchk state when relevant

Report these states separately:

```text
submitted
running
scheduler_completed
normal_termination
collected
parsed
scientific_gate_passed
blocked
failed
```

Do not report `scientifically_successful` unless product evidence and claim gates exist and pass.

## Recovery Rule

Before continuing a historical attempt, check its verified descendants and retain
separate geometry and electronic-checkpoint parent identities. Reuse an accepted
matching stage instead of repeating an old next-action entry. Normal termination
and one imaginary frequency do not establish the requested TS: inspect its mode,
species/H connectivity and IRC endpoint connection to the intended reaction. Keep
minimum, TS and incomplete scan acceptance separate. Pair geometry/static/frequency
states using the same declared method, electronic state, temperature, solvent and
standard-state convention before combining thermochemical terms. If a continuation
changes those choices, preserve it as an explicit method branch and assess it anew.

Use recovery tools only inside the authorization boundary:

- classify error before proposing recovery
- preserve original input, route, and checkpoint refs
- do not silently change method, basis, charge, multiplicity, or scientific defaults
- record whether restart is a continuation, resource adaptation, or method change proposal

Scratch cleanup and job cancellation require explicit authorization.
