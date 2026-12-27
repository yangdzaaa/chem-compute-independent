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

If a saved task and its event disagree on project, task ID, event ID or
timestamp, stop using that row. Recover the matching event from the original
history. For a missing predecessor, check the imported event archive first.
After a file was saved with revision recording pending, keep its journal
and recovery bytes. Reconcile before restoring an earlier revision. Recheck
the current file hash if another editor has changed it.

## Resume a local project move

Preview an authorized move of an inactive local analysis directory. Replace
the paths with the actual project and its relative source and destination.

```json mcp=chem_compute_project_tasks case=preview_analysis_move
{"project_root":"<project_root>","view":"organize","layout_moves":[{"source":"legacy","destination":"04_分析/recovered","reason":"Keep analysis files together"}]}
```

Check the proposed destination and active paths before execution. A collision
may have selected another name. To apply the reviewed plan or resume after a
disconnect, keep the same project, evidence root and original move list.

```json mcp=chem_compute_project_tasks case=resume_analysis_move
{"project_root":"<project_root>","view":"organize","layout_moves":[{"source":"legacy","destination":"04_分析/recovered","reason":"Keep analysis files together"}],"execute":true}
```

Match the returned `migration_ref`, each move's state and the destination
contents. A move can be `done` while `migration_pending` reports other
unassigned files. A newly created directory at the old path belongs to a
separate operation. Leave it intact. On an identity conflict, preserve both
copies and compare the original inventory with the current bytes and links.
Keep the original archive when resolving an interrupted move. An older
checkpoint may lack the source directory identity. If the source still
exists, verify its origin separately before deciding which copy to retain.

## Service recovery

Qdrant publication and cleanup use local locks for cooperating clients
sharing an evidence root or a temporary directory. On a busy response, check
the active alias and generation before retrying. Clients sharing neither
directory, external writers and separate hosts need coordination.
If the Qdrant client warns of a version mismatch, verify the exact server
and client pair on an isolated collection before publishing. A successful
query alone does not establish safe alias recovery.

JetStream acknowledges a persisted effect receipt. Check a new receipt
against the run, authorization and delivery attempt. A redelivery can reuse
the first receipt after its stable identity is verified, even when the
delivery count has increased. Acknowledgement alone cannot
establish scientific completion. After a consumer has been recreated, use
its current owner for rollback. The older owner must stop on a creation
identity mismatch, even for the same name and configuration.

On the first SQLite open, a reader can see the file before the writer
commits its tables. Read-only access waits briefly for initialization and
never creates a database or repairs a table. If opening still fails, check
the writer and retry the same read after it completes. Preserve a damaged
database and its journals for recovery. A missing current table alongside
retained history blocks initialization. Do not submit again based on a
failed read.

For PostgreSQL, a missing current or history table in an existing pair blocks
initialization. Restore both from a consistent source. Creating a blank table
would lose the link to earlier revisions.

On SQLite and PostgreSQL, a scheduler job binding and its execution attempt
are committed together. A revision conflict leaves the attempted write
uncommitted. Reconcile against the winning revision and scheduler receipt
before deciding whether another action is needed.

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
