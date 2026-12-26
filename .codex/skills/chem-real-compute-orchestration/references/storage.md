# Recover stored results after reconnecting

Reuse the original project root, task IDs, execution mode and evidence store.
After a lost response, first read the task record. A missing record, a stale
version or a failed integrity check cannot establish that a submission failed.
Reconcile the original claim, working directory and job before another attempt.

For a local VASP relaxation with an existing OUTCAR, record the analysis once
if it has not yet been recorded. Replace the project root and the relative
output directory with the authorized inputs. This reads local outputs and
writes project metadata. It does not submit a calculation.

```json mcp=chem_compute_project_analyze case=store_local_result
{"project_root":"<project_root>","engine":"vasp","backend":"local","task_family":"relax","local_outputs":{"relax-1":"relax-1"},"execute":true}
```

After restarting the client, retrieve saved results without reading output
files again. Substitute the actual IDs, including any whose recording is
uncertain. Check each returned `analysis_id` against the original receipt.

```json mcp=chem_compute_project_tasks case=reopen_results
{"project_root":"<project_root>","task_ids":["relax-1","unconfirmed"],"view":"results"}
```

Keep valid rows on a partial page. Resolve `missing_task_ids` separately.
Reuse a page only for the same selection and an unchanged `task_version`.
`metrics.energy_ev` is the recorded energy in eV. A recorded analysis alone
does not establish comparable reference states, force convergence or scientific
qualification. Check the output identity and `assessment_status` before reuse.
If the task store reports an integrity error, keep the original evidence and
recover the matching snapshot from a verified source before reading again.
Use the exact snapshot reference returned for the admission and revision.
An empty, malformed or mismatched reference cannot select the latest snapshot.

Qdrant publication and cleanup use a local lock for cooperating clients
sharing the same evidence root. If publication is busy, recheck the active
alias and generation before retrying. Separate roots and external writers
require coordination. This lock provides no distributed exclusion.

For PostgreSQL, a missing current or history table in an existing pair blocks
initialization. Restore both from a consistent source. Creating a blank table
would lose the link to earlier revisions.

For PostgreSQL campaign workers, a bound dispatch claim reserves capacity
before the runner is called. A lost reply leaves the claim unresolved.
Only a matching committed dispatch receipt can bind the run automatically.
Never clear an unresolved claim on elapsed time alone. A confirmed rejection
before submission releases the reservation. A failed reservation before
commit can be retried if reported as `runner_unavailable`. If the commit
outcome is uncertain, reconcile first. A repeated collection can reuse
the first committed nonempty reference list after checking its task, run,
runner and terminal state. Older lists without that binding require a matching
runner response before reuse. The digest covers references, so verify
artifact bytes separately.

When checking an exported result package, compare the graph, object and
manifest identities against the saved receipts. For retained S3 artifacts,
check both version IDs and the timestamp with its time zone. A historical
retention receipt alone cannot confirm that the versions are still available.
