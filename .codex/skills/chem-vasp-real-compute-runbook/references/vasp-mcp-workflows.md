# VASP MCP workflows

Use `chem_compute_list_tools` with the named domain and tool to read the current schema, then use `chem_compute_call_tool` to invoke it. If the installed server returns an older schema, reconnect to the upgraded MCP before relying on these fields.

## Audit and queue

Use `task_dirs` relative to `project_root` or a UTF-8 CSV/TSV manifest with a `workdir` column. Quote directory names containing commas in CSV. JSON accepts a list or one of `tasks` and `task_dirs`. Relative rows use the manifest directory. Empty lists and header-only tables select nothing. Inspect `inventory_errors` on partial results, correct the listed rows and verify the count. A running child stage can appear under its selected parent. Queue entries for ancestors and siblings never widen the selection.

Without a list or manifest, discovery checks the project root and five directory levels below it. Use an explicit manifest for deeper layouts, more than 500 directories or incomplete discovery. The remote classifier uses batched tails by default. Request `remote_max_file_bytes` only when per-directory snapshots are needed. Set `include_scheduler_state=false` to skip node and queue probes in the monitor.

```json mcp=classify_vasp_campaign case=selected_manifest
{"server":"vasp","tool":"classify_vasp_campaign","arguments":{"backend":"local","manifest_path":"/project/tasks.csv","include_scheduler_state":false}}
```

For an ionic relaxation check `metrics.latest_force_block_complete` before comparing `active_max_force_ev_per_ang` with the magnitude of a negative `ediffg`. `max_force_ev_per_ang` includes fixed atoms in a complete table. The two atom indices are one-based. A missing mask, incomplete force table or unavailable projection leaves the movable force unknown. Inspect that task's full output before judging convergence. A positive `EDIFFG` refers to energy change. Keep electronic convergence, changed structures and NEB path forces separate.

```json mcp=monitor_vasp_campaign_readonly case=selected_outputs
{"server":"vasp","tool":"monitor_vasp_campaign_readonly","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","task_dirs":["/scratch/project/calculations/static_01","/scratch/project/calculations/static_02"],"include_scheduler_state":false}}
```

`unverified` with `check_job_status` means partial output alone cannot identify an active or terminated job. Match the project task, scheduler allocation and working directory before continuing. For `retry_observation`, restore the read first. A missing stage can justify preparing inputs only when absence was confirmed. A finished file check alone does not authorize the next calculation.

To survey collected static, optimization and MD runs under one directory, call
`classify_vasp_campaign` with `backend="local"` and `project_root` alone. Metadata
and named task directories take precedence over explicit INCAR settings.
In each task's metrics, `ionic_steps` counts closed OSZICAR footers across
restarts. `oszicar_last_step` is the last printed ionic index, which may reset.
`oszicar_last_electronic_iteration` is the final readable electronic N for
that footer, not a row count. `oszicar_pending_electronic_rows` counts later
DAV/RMM/CG/CGA rows. A trailing incomplete record is flagged and excluded.
Read the OUTCAR tail's TOTEN and force independently: files can advance at
different times. Neither a completed footer nor touching NELM proves the
calculation finished or failed. Check MD duration with `vasp_parse_aimd`.

For `classify_vasp_campaign`, batches keep ordered electronic and ionic events within the same transport limit as individual checks. On `campaign_completion_evidence_oversized` or `remote_summary_invalid_events`, inspect only that task with a fresh bounded read or the collected outputs. Check stderr for actual runtime errors. An MPI banner or an ordinary ZBRENT iteration alone does not indicate failure.

For a remote task, bind the target and the same absolute project `remote_root` for the parser, parameter recommendation (including `chem_compute_recommend_engine_settings`), queue estimate and preflight. Each parser requests just the named file. A confirmed absence is `remote_parser_file_missing`. For `remote_parser_file_incomplete`, inspect the read status and size. Collect the file for local parsing if it exceeds the snapshot limit. A read failure does not establish that inputs are missing or need to be staged.

```json mcp=vasp_parse_oszicar case=bounded_remote_log
{"server":"vasp","tool":"vasp_parse_oszicar","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","path":"/scratch/project/calculations/static_01/OSZICAR"}}
```

```json mcp=vasp_cost_queue_strategy case=bounded_remote_cost
{"server":"vasp","tool":"vasp_cost_queue_strategy","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","workdir":"/scratch/project/calculations/static_01","task_family":"static","resources":{"ntasks":2}}}
```

The cost estimate reads only the POSCAR or KPOINTS needed to fill omitted inputs. With a positive atom count and a three-component positive integer mesh it skips transport. Give only one consistent mesh across aliases. Total tasks take precedence over nodes times cores per node. Check unparseable inputs separately from missing files. A static single point needs no new movement constraints. Keep existing flags and review the method, structure and sampling independently.

Check the task, allocation and working directory in `chem_compute_project_status` before passing the observed [Slurm state](https://slurm.schedmd.com/job_state_codes.html) to the stage diagnosis. The example uses a confirmed memory termination. Bind the actual project root and task path for remote reads.

```json mcp=diagnose_vasp_stage_failure case=remote_memory
{"server":"vasp","tool":"diagnose_vasp_stage_failure","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","workdir":"/scratch/project/calculations/static_01","task_family":"static","scheduler_state":"OUT_OF_MEMORY"}}
```

- For `scheduler_out_of_memory`, compare allocated memory and peak usage. SIGKILL alone cannot identify an OOM. Keep the first signal and per-signal counts. If the main loop started before the first printed electronic step, inspect the matched OUTCAR for iterations. A stack change is a separate controlled test.
- For remote diagnostics, audits and restart previews, continue with the returned `target`, `workdir` and the same authorized root. `snapshot_workdir` and local parser paths are temporary. Use `evidence[].source_path` for the remote failure logs. An observed WAVECAR or CHGCAR still requires compatibility checks.

```json mcp=prepare_vasp_restart case=remote_preview
{"server":"vasp","tool":"prepare_vasp_restart","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","workdir":"/scratch/project/calculations/relax_01","mode":"continue","dry_run":true}}
```

- `dry_run=true` always previews, even with `write=true`. Remote fixtures cannot write. If a write returns `retry_permitted=false`, verify the remote inputs and original allocation before planning another attempt. Preserve earlier outputs.
- A partial output cannot establish that a job is running. If the snapshot is incomplete, restore read access within the same root and retry diagnosis. After confirmed failure, check the restart geometry and checkpoint before choosing a restart. When these are missing, use `project_recover` with `recovery_mode=original` and a fresh destination, compare all prepared hashes and change only the intended resource. Recovery alone submits nothing.

- In `chem_compute_real_run_status` and `chem_compute_project_status`, [Slurm StartTime](https://slurm.schedmd.com/squeue.html) for a pending job is an estimate. Read `estimated_start_time` when available. A changing forecast does not establish a restart. Wait for an actual allocation before attributing node, elapsed time or calculation output to the new attempt. Check the pending reason and dependency status independently.
- Check `scheduler_timezone` before comparing Slurm timestamps. Project status probes and native follow-ups use UTC. A full monitor snapshot can use `site_local`. Convert timestamps to the same time zone before assessing a restart. An unknown site offset leaves the comparison unresolved.
- For `allocation_status="cancelled_before_start"`, `inspection.scheduler.unallocated_receipt` keeps the accounting values. Slurm recorded cancellation with no assigned nodes and zero elapsed time. Do not attribute old files or an exit code to a VASP process. A short job with an actual node or a batch step may have run even when elapsed time rounds to zero.
- A cancelled request may still list its requested cores in `AllocCPUS`. With `None assigned`, zero elapsed and CPU time, empty `AllocTRES` and no step evidence, keep that count only in the accounting receipt.
- For `classification.state="cancelled_before_start"` review the cancellation and submission identity. There is no solver failure or output to diagnose for this attempt. A batch overview uses the same `classification_state`.

- Use `vasp.vasp_compute_task_audit` for one calculation or supply `task_directories` for explicit local or collected directories under `workdir`. A single remote task audit can include `vib/OUTCAR` or `vib/OUTCAR-`. A tail-only frequency observation is partial evidence. Read `output_trends` and `iteration_limits` from `vasp.vasp_diagnose_convergence` or project analysis when investigating force, energy, timing and NELM contacts.
- Use `chem_compute_project_adjust_queue` for a registered pending Slurm job in the current project task. Preview the requested `priority`, `nice` or `partition` change. Supply the applicable project authorization before `execute=true`. Priority and Nice are mutually exclusive.

For a fixed-geometry single point, check the inputs before making any claim about relaxation.

```json mcp=vasp_compute_task_audit case=independent_static_inputs
{"server":"vasp","tool":"vasp_compute_task_audit","arguments":{"backend":"remote","target":"my-cluster","remote_root":"/scratch/project","workdir":"/scratch/project/calculations/static_01","task_family":"static","stage":"preflight"}}
```

The dependency check returns `REVIEW` when no parent was declared for this input check. A declared but unverified relaxation still blocks the handoff. Acceptance of a relaxed-source result requires its accepted parent. Empty WAVECAR and CHGCAR files appear under `directory.empty_restart_artifacts` and provide no restart evidence.

## PWscf geometry to POSCAR

For an existing QE input use `structure.structure_convert_with_ase` with `input_format="espresso-in"`, `output_format="vasp"` and a new local `output_path`. Check `geometry_round_trip`, `espresso_site_labels` and, for constrained structures, `constraint_round_trip`. The ordered geometry is exported in Å. Cartesian QE `if_pos` triplets are mapped to equivalent VASP Direct flags only when representable. Keep a native QE job for distance or angle constraints. The POSCAR does not transfer pseudopotentials, species-specific electronic settings or isolation corrections. Read `espresso_electronic_boundary` only as a record of explicit `assume_isolated` or `esm_bc` settings, not a declaration of physical lattice periodicity. For a later finite-difference calculation, confirm that the selected Cartesian Hessian subspace still agrees with the Direct relaxation flags.

Use the receipt’s `output_sha256` as `expected_structure_sha256` in `vasp_recommend_task_settings` with the output directory, filename, target task and explicitly reviewed lattice periodicity. Check element runs and POTCAR order before preparing any job. For any converted POSCAR, pass the receipt’s `atom_mapping.potcar_labels` unchanged as `potcar_labels` to both `vasp_potcar_verify_order` and `vasp_input_bundle_compile` when present; without ordered evidence, never report same-element potential assignments as verified.

## Magnetism and vibration

- Use `vasp.vasp_recommend_task_settings` with `include_element_magmom` for the packaged element table, or `magnetic_order` for Wyckoff candidates, explicit `inherit_bulk` site mapping, or `distance_afm` propagation. Distance propagation takes zero-based target anchors and optional excluded atoms. Review conflicts and unassigned indices before choosing a collinear candidate. Use `vasp.vasp_soc_magnetism_check(include_site_moments=true)` to compare the initial and final per-site collinear moments.
- For adsorbate-only vibrations, use the `phonon` recommendation with `bare_slab_workdir` and explicit lattice-order `periodic_boundary_flags`. Without them, legacy matching wraps all three directions. Check `recommendation.adsorbate_vibration`: the support assignment must be complete, the mobile atom set unique at the given cutoff, and the proposed mobile atoms unconstrained. For ambiguous same-element matches, pass reviewed `adsorbate_indices` or the complete `slab_indices` with `atom_indices_index_base` (default 1); explicit roles must still agree with the structure. Verify the bare/system digests and zero-based output groups before passing `selective_dynamics_policy` to the input compiler. Its local `expected_mode_count` is not the mode count of an unconstrained slab. For a local candidate, pass the reviewed `recommendation.adsorbate_vibration.preview_parameters` plus a fresh `workdir` to `vasp_input_bundle_compile`. The main preview remains the original system. When `displacement_review.basis_source=planned_constraints_before_vaspkit`, `input_components` counts the original flags and `requested_components` the proposed subspace. This is not a generated POSCAR: check the actual flags after VASPKIT before using the structure digest or collecting the modes. Use `vasp.vasp_parse_phonon` with `frequency_outcars` to summarize explicit files, or with `temperature_k` and `expected_mode_count` for the fixed-geometry harmonic correction.
- Use `vasp.vasp_neb_qualify_barrier` with `prepare_ts_frequency` to stage local inputs from the reviewed transition image. Supply the collected NEB directory, a new output directory and the displacement. Use the returned project preparation arguments to hand off the child task. The optional `harmonic_correction` input uses explicit initial, transition and final frequency files.

用已复核的完整资格请求替换下例的 `request`。选择唯一内峰及本次运算的 CONTCAR、INCAR、KPOINTS 和本地授权的 POTCAR，独立核对后两者与归档输入摘要。新建目录不能覆盖旧结果。模板 `vasp.neb_transition_finite_difference.v1` 保留父电子方法，改用 IBRION=5、ISIF=2、NFREE=2、NSW=1、ISTART=0、ICHARG=2；先复核 EDIFF 和指定步长。

```json mcp=vasp_neb_qualify_barrier case=transition_hessian
{"server":"vasp","tool":"vasp_neb_qualify_barrier","arguments":{"request":{},"prepare_ts_frequency":{"neb_workdir":"/path/to/project/03_计算/band","output_directory":"transition-fd","potim_angstrom":0.015}}}
```

若只位移选定原子，在 `prepare_ts_frequency` 中加 `selective_dynamics_policy`。例如仅两个原子的峰像可用 `{"groups":[{"name":"active","role":"active_site","indices":[0],"constraint":"mobile"},{"name":"support","role":"support","indices":[1],"constraint":"fixed"}]}`。索引按峰像 CONTCAR 从 0 起，分组须完整且互斥。移动组不解除已有方向约束，原掩码已满足时直接沿用。新增整原子冻结会在临时目录用本地 VASPKIT 402 生成，校验几何和全部布尔标记；不可用、写错或全冻结时不生成子任务。核对 `ts_frequency_input.selective_dynamics_policy.fixed_indices_0based` 与实际 POSCAR。

`ts_frequency_input.project_prepare_arguments` 加上 `project_root`、独立的 `task_id` 后传给 `chem_compute_project_prepare` 做本地预览。确认 `ts_frequency`、活动笛卡尔分量数和结构摘要；截去速度或另定选择性约束时分别核对原始和新结构摘要。全固定或沿用的松弛允许方向与[有限差分](https://vasp.at/wiki/Phonons_from_finite_differences)不等价时，先复核约束，不强行指定模数。

回收后把 `frequency_readback.arguments.workdir` 指到对应的频率运算目录，核对输入摘要并将 `frequency_readback` 传给 `chem_compute_call_tool`。无需温度即可查看 `state_mode_review` 对指定 OUTCAR 的模数与虚频检查。即使另有声子谱也只读此项核查候选。缺模、虚频数错误或未正常终止须复核。`counts_match` 不验证虚频方向或下坡连通性。热校正另给 `temperature_k`。

## Charge and electronic structure

- In `vasp.vasp_charge_post_check`, use `prepare_fragments` with a parent CHGCAR for two fragments, or with `system_structure` and an explicit `fft_grid` for all three structures. With `reference_inputs` and an output directory, the tool can generate static inputs from the neutral reference. For an existing CHGCAR, check `parent_density.integral_e` against the parent calculation. Automatic neutral input preparation compares this electron count to the ordered PAW valences within 0.001 e; equality does not prove a common run. For a charged parent omit `reference_inputs` to split coordinates only, choose fragment charges and spins independently, and check the expected signed residual after collection. Review vacuum and NBANDS suggestions separately from the written INCAR. Use the project tools for each calculation. After collecting all three densities, use `charge_difference`, optionally with `verify_reference_inputs` and `volume_output`.
- Use the same charge-post tool with `prepare_elf` or `inspect_elf` for ELF, or `prepare_lobster_reference` with reviewed `lobsterin` and explicit `nbands` for a COHP reference. Use `electronic-post.lobster_run_and_parse` with `parse_only=true` and `cohp_label` to read an existing curve. Use `electronic-post.bader_run_and_parse` with `parse_only=true` and `include_valence_deltas` to compare existing Bader populations with PAW valence. For native Bader with `reference_density`, check `reference_density.alignment`: matching VASP lattice, mesh and periodic site coordinates do not prove common run identity or all-electron content. A permuted reference does not reorder ACF rows. VASP 4 headers without symbols leave elements unverified, and other formats require independent alignment review.
- Use `vasp.vasp_parse_dos_band` with `occupancy_cutoff` to review EIGENVAL coverage and spin-resolved band-edge k points. Use `projected_dos` with explicit DAT inputs and orbitals for summation and optional `output_dat` or `output_png`. The PNG displays spin-down on the negative half-axis. DAT output retains the stored signs. Use the target environment's VASPKIT when the workflow needs to produce its DAT files.
- Use `fixed_charge_series` with explicit charge points, potential reference and vacuum side. Give fractional c-axis vacuum windows when using a LOCPOT fallback. Treat the fit as fixed-charge work-function analysis. Check each point’s lattice and observed composition; conflicting cells, species counts or PAW labels block interpolation. Missing evidence is not verification. Keep distinct adsorption configurations in separate series even when composition agrees.

## AIMD and trajectories

- Use `vasp.vasp_recommend_task_settings` with family `aimd` and `aimd_temperature_schedule` for pure-DFT annealing or equilibrium inputs. Use `vasp.vasp_parse_aimd` for temperature trends and `slow_growth` to integrate the selected coordinate from an existing REPORT. For MLFF training and refitting or ICONST preparation, check the available engine workflow before promising automatic staging.
- Use `structure.structure_convert_with_ase` with `frame` to extract one frame, or `append_input_paths` to concatenate same-format trajectories in order.
