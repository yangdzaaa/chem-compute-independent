# Recover stored results after reconnecting

Reuse the original project root, task IDs, execution mode and evidence store.
After a lost response, first read the task record. A missing record, a stale
version or a failed integrity check cannot establish that a submission failed.
Reconcile the original claim, working directory and job before another attempt.

On `input_snapshot_unavailable`, retain the task and job IDs and inspect
their submission history. Restore only from a single regular file with
verified size and digest. Preserve conflicting files or linked copies
for inspection, and avoid a second submission.

On workbench restart, reopen the same project and check the operation and
task history. When using the workbench HTTP API, supply a unique request_id
for submit or cancel. Repeating that ID with the same project, task, action
and body returns the original operation. A different body conflicts. An
uncertain operation still requires reconciliation. Without an explicit ID,
look up the existing operation before taking any further action.

New workbench observations of bound runs have no default one-day cutoff.
They use status reads only, leaving execution authorization unchanged.
Existing deadlines, including historical deadlines of unknown origin,
remain in force. A stopped monitor stays stopped. An expired monitor needs
explicit recovery according to its own settings. Check the last sampling
time and the job and working directory before using recorded force values.
Total and active force maxima can differ for constrained atoms. A previous
sample or a resumed observation cannot establish convergence.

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
For native Gaussian and ORCA runs, match the recorded project `analysis_id`
to the original receipt. A complete, matched collection points to review.
Check ORCA's `metrics.quality.method_species_binding` and `blockers` before
using the energy for the requested structure and method.
Resume an incomplete transfer even if some metrics can already be read.
Reuse a page only for the same selection and an unchanged `task_version`.
`metrics.energy_ev` is the recorded energy in eV. A recorded analysis alone
does not establish comparable reference states, force convergence or scientific
qualification. Check the output identity and `assessment_status` before reuse.
If the task store reports an integrity error, keep the original evidence and
recover the matching snapshot from a verified source before reading again.
Use the exact snapshot reference returned for the admission and revision.
An empty, malformed or mismatched reference cannot select the latest snapshot.
Recover the corresponding admission revision before continuing an attempt.
Check the task reference type, executable node and exact ticket membership.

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

Discover the `services` tools with `chem_compute_list_tools` and call them
through `chem_compute_call_tool` with `server="services"`. Substitute the
original project root, the authorized configuration file and your actual
relative paths. Keep the same external evidence root after reconnecting.
Check the selected backends with `services_status` first. A file put uses
the project's selected stores and can upload bytes to MinIO.

```json mcp=services_file_put case=record_analysis_file
{"project_root":"<project_root>","config_path":"<config_path>","source":"reports/adsorption.md"}
```

After a lost reply use `services_file_list` and `services_file_inspect` to
match the source and SHA-256. A partial mirror receipt does not confirm
both copies. Repair the unavailable backend before repeating the same put.
Recover to a new path, then compare the returned SHA-256 and the recovered
bytes with the original digest.

On filesystems without hard links, an interrupted exclusive copy can
leave a partial file. Preserve it for inspection and use a different
destination for recovery. A failed hash check on a revision blob requires
the original verified recovery bytes. Retrying a save will not overwrite it.

```json mcp=services_file_get case=recover_analysis_file
{"project_root":"<project_root>","config_path":"<config_path>","artifact_id":"<artifact_id>","destination":"recovered/adsorption.md"}
```

Keep the migration ID. After a disconnect check `services_migration_status`
and compare the inventory with the original inputs. Resume the same apply,
activation or rollback only when its phase and project settings agree.
An identical configuration can belong to a different migration. On a revision
conflict, recheck the selected index and the original transition before
replanning. Legacy interrupted switches without ownership evidence may
require reconciliation. Rollback retains copies.

Check profile names, endpoints, buckets and credential references before
planning. If a destination changed, was absent at preview, or was never
recorded by an older remote plan, review the destination and make a fresh
plan before copying. For rollback restore the original profile first.
If the old plan lacks a binding, reconcile the retained receipts and
previous settings before explicitly reselecting a verified configuration.
Staging the same search index on another profile keeps the original copy
available until the switch and again after rollback.

For search, match the immutable index ID, source records and embedding
model. A changed SQLite write-ahead log can change the vectors even when
the main database digest matches. If the logical snapshot changed, replan
from the intact database. A missing or damaged cache entry can be recomputed. On a source
or vector mismatch, preserve the original index and verify the migration.
If the selected destination has no valid collection name, verify the copy
and profile binding before querying. An empty lexical result means the
preserved local text had no matches. For a local index built with imported
vectors, provide a nonzero query vector in the same embedding space.
This example uses a three-dimensional fixture with the first axis as the
query. Replace it with the real query vector and check each source reference.

```json mcp=services_search_query case=imported_vector_lookup
{"project_root":"<project_root>","mode":"semantic","vector":[1.0,0.0,0.0],"top_k":1}
```

Cosine imports require finite nonzero vectors. Publication normalizes
them before float32 storage and checks each point once by ID on readback.
Qdrant-only queries check each returned cosine against the original vector
with an absolute tolerance of 0.00001 for numerical rounding. Use compare
mode to check overlap with a full local ranking. Similarity scores rank
documents and do not validate scientific claims.
After changing a bucket, namespace or credential reference, recheck the
selected profile and perform a new authorized round trip. A successful
connection probe does not verify an earlier file or retrieval operation.

During task history recovery, each delta must follow its actual predecessor
and agree with the event time, action, status and project identity. If
reconstruction fails, keep the original event archive and current snapshot
separate until their relationship has been checked.
Recent task pages sort by the instant across time zones. Use the returned
cursor unchanged. A count and its page share a snapshot, but later pages
can reflect intervening commits.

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
uncommitted. If a required current row or retained history entry is skipped,
the entire local transaction rolls back, including any new binding.
Queue completion and release of eligible dependent tasks also commit
together. If a release was skipped, resolve the storage failure and retry
collection with the same run, attempt and output references.
Reconcile against the winning revision and scheduler receipt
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
