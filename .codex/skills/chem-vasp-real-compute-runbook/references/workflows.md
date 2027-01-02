# VASP 专项示例与复核

[返回 VASP 主入口](../SKILL.md)

## 增量巡检与活动力

重新打开已回收任务时，若原输入快照不可用，`chem_compute_project_analyze` 可在原项目的同一任务目录核对 POSCAR、KPOINTS 和 INCAR。仅将字节数与 SHA-256 都匹配的输入放入本次解析快照，记录在 `analysis_input_identity`。这不会改写原始文件或补发任务，但可能刷新工作台投影；要求项目只读时改用[旧数与本地原件只读核对](../SKILL.md#旧数与本地原件只读核对)。约束无法核实时保留总受力，不能据此判定活动力已收敛。

吸附优化先看项目摘要 `diagnostic_summary.force_ionic_iteration`，同一张 OUTCAR 力表的 `max_force_atom_1based` 是原始最大力原子，`active_max_force_atom_1based` 是按 POSCAR 可动方向投影后的最大力原子，序号均从 1 开始。固定层的大力不直接判定优化失败。若出现 `vasp_force_constraints_unverified`，先核对同次输入和固定分量是否移动；详情 `outcar_summary.poscar_projected_max_force_ev_per_ang` 仅为按冲突掩码试算的值。即使 XML 与 OUTCAR 的末帧匹配，也不证明这组约束实际生效。

在 `force_history` 中，`step` 是完整受力块顺序号，`ionic_iteration` 是 OUTCAR 明示的离子步号。某一步可能只有电子迭代，没有完整力表。跨文件核对时先确认是同一次运行，再按离子步号匹配，缺步留空。步号未知时保留受力读数，勿按行号关联 SCF。力趋势只比较最近一段连续记录，不能用早期 SCF 异常直接决定取消。

For monitoring a growing local OUTCAR or OSZICAR, use `vasp_parse_outcar_summary` or `vasp_parse_oszicar` with `incremental=true`. Check `read_strategy`, pending lines and the latest complete frame. Prefix checks are sampled on growth and history is bounded to 12 steps. Use full verified parsing for qualification. To collect a new snapshot via `remote_transfer_get`, set `incremental=true` and optionally pass `previous_local_path` under the allowed local root. Use a new destination with the same filename. Check `snapshot_current` and source changes before interpreting the result.

```json mcp=vasp_parse_outcar_summary case=local_progress
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"path":"/path/to/OUTCAR","incremental":true,"persistent_cursor":true}}
```

Keep `observation_version` per path. Supply it as `if_observation_version` on the next call and reuse the preceding metrics when `not_modified=true`. Local router batches accept up to 100 items per call, each with its own path and version. `persistent_cursor=true` reuses parser state under `CHEM_COMPUTE_EVIDENCE_ROOT` across local processes. Check `cursor_restored`, `bytes_read` and `source_modified_at_unix_ns` for resume status, log I/O and freshness. A missing or unusable cursor falls back to parsing the current file. Inspect `first_force_block`, `force_history`, `executed_optimization_settings` and `electronic_cycles` within the reported segment. A partial final line or force block remains pending until it is complete. Use `parse_timeout_seconds` to bound each item's parsing time at chunk boundaries. For a missing log, resolve the collection path through the bound task, then retry the affected item.

Set `prefix_verification="full"` when a writer may modify earlier parsed records while appending. Growth reads and hashes the complete parsed prefix before resuming the parser. If the hash differs, the observer reparses the file. `parsed_prefix_sha256` covers bytes through `complete_line_offset`, excluding a pending line. The default sampled check uses less I/O. `incar_modified_at_unix_ns` tracks the local input file, while `executed_optimization_settings` comes from OUTCAR. In a batch, set `changes_only=true` to omit transport and detail fields for unchanged complete items. Keep the caller's item IDs and versions. Retry missing files individually after collection.

Use the active force from the last complete frame. With mixed selective-dynamics flags the observer projects forces along the frame's lattice directions, using POSCAR until OUTCAR prints the cell. Review `last_electronic_iteration` and `electronic_cycles` for the newest SCF. The total moment is the last value printed in OUTCAR in μB. An OSZICAR ionic row carries its own moment when VASP prints `mag=`.

```json mcp=vasp_parse_outcar_summary case=verified_progress
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"path":"/path/to/OUTCAR","incremental":true,"persistent_cursor":true,"prefix_verification":"full","changes_only":true}}
```

Use `prefix_verification="append_only"` for a trusted local writer when the filesystem reports append-only protection throughout the cursor lifetime. The reader resumes on the same inode without reading the old prefix. Loss of protection blocks this mode. Use full verification for ordinary mutable snapshots.
If the reader observes protection cleared, it discards the append-only cursor and checkpoint. Re-enabling the flag after that observation starts a complete read. The reader can only observe the flag at read time. Use full verification when an owner or privileged writer may clear and restore protection between reads.

```json mcp=vasp_parse_outcar_summary case=append_only_progress
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"path":"/path/to/OUTCAR","incremental":true,"persistent_cursor":true,"prefix_verification":"append_only"}}
```

For many local OUTCARs use `observation_page` with stable item IDs, exact paths, and the prior `observation_version` per item. Continue with `next_offset` and `page_token` from the same ordered request. Start a new page sequence if entries or previous versions change. `changes` includes changed, incomplete and error-marked items. Use the single-path tool for full evidence. The I/O counters cover source payload and cursor payload separately.
Each page request carries the ordered manifest. For mostly unchanged polls, use up to 500 items per page to reduce repeated request bytes, or send independent groups with offset zero. Use small pages for the initial poll when every item returns a receipt.
The change row includes the raw peak force. The active peak is available when the corresponding POSCAR supplies the constraint mask.

```json mcp=vasp_parse_outcar_summary case=progress_page
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"incremental":true,"persistent_cursor":true,"observation_page":{"entries":[{"id":"relax-1","path":"/path/to/relax-1/OUTCAR"}],"limit":100,"workers":2}}}
```

For recurring polls, split the local list into pages of at most 500 items and set `retain=true` when sending each page for the first time. Poll again using only the returned `page_ref`, the same parser options and a limit that covers the page. A complete healthy item with matching OUTCAR, POSCAR and INCAR identities skips both the log and full parser checkpoint. Changed and unhealthy items still run the incremental parser. Store the latest reference for each page. If a reference is missing or damaged, resend the original entries for that page. The result remains a progress observation.

```json mcp=vasp_parse_outcar_summary case=retained_progress_page
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"incremental":true,"persistent_cursor":true,"observation_page":{"entries":[{"id":"relax-1","path":"/path/to/relax-1/OUTCAR"}],"limit":500,"workers":2,"retain":true}}}
```

To change one retained shard, send `edit_entries` with its `page_ref`. Removed IDs must exist and replacements retain their positions. New IDs append in request order. An unchanged ID and path retain their observation. Use the returned reference for the next poll. A corrupt reference still requires that shard's original manifest.

```json mcp=vasp_parse_outcar_summary case=edit_retained_progress_page
{"server":"vasp","tool":"vasp_parse_outcar_summary","arguments":{"incremental":true,"persistent_cursor":true,"observation_page":{"page_ref":"0000000000000000000000000000000000000000000000000000000000000000","limit":500,"workers":2,"edit_entries":{"remove_ids":["relax-1"],"upsert_entries":[{"id":"relax-2","path":"/path/to/relax-2/OUTCAR"}]}}}}
```

Use `ionic_steps=[]` on `vasp_parse_vasprun` for the last closed ionic frame or list up to 20 one-based frame numbers to retain earlier frames. Forces are in eV/Å and positions are fractional. For a complete local directory, enable `compare_local_outputs` to check the last XML frame against OUTCAR, OSZICAR, POSCAR and CONTCAR. Check `output_crosscheck.issues` for source disagreements. If XML is half-written, its last closed calculation remains available for review while final acceptance stays blocked.
Supply `force_groups` as named sets of one-based atom indices to read constraint-projected maxima by group. Check `final_electronic_review` separately for SCF agreement, explicit convergence and NELM contact. If a newer OSZICAR cycle is pending or the cell or forces disagree, collect matching files from the same completed attempt and repeat the cross-check.
For relaxation, positive EDIFFG requires the final adjacent energy pair to agree across the three logs. The structural check also compares fixed fractional coordinates in POSCAR and CONTCAR. Inspect the recent raw-force trend alongside the first windows to review oscillation independently of the stop test.
With `ionic_steps=[]`, review `dfpt_dielectric` for the dimensionless ion-clamped tensor and the electronic plus ionic tensor when both are present. Recover the complete `LEPSILON` output if a tensor is missing or invalid. `electronic_smearing` reports `SIGMA/k_B` only for executed Fermi–Dirac occupations (`ISMEAR=-1`). The phonon temperature and configurational populations each require their own inputs.

## 声子与热输运

Use a weighted phonopy `mesh.yaml` and explicit `mesh_temperatures_k` to calculate fixed-volume vibrational quantities per primitive cell. Recover the complete mesh if q-point multiplicities, mode coverage or units fail validation. If you supply `pressure_gpa`, the output includes both `F+pV` and vibrational `U+pV` at that volume. Each result omits the static electronic energy.

Use the phonon family parser to inspect OUTCAR modes even when a phonopy force-constant file is absent. For postprocessing, `ready` checks for a nonempty regular local input. Restore missing, empty, linked or directory entries from the correct collection. A ready step still needs a content check.

```json mcp=vasp_postprocess_route case=phonon_readiness
{"server":"vasp","tool":"vasp_postprocess_route","arguments":{"workdir":"/path/to/collected-phonons","task_family":"phonon"}}
```

```json mcp=vasp_parse_phonon case=weighted_mesh
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/collected-phonons","mesh_temperatures_k":[0,0.05,300],"pressure_gpa":2,"interpolate_k":[150]}}
```

Check `mesh_review` for THz frequencies, primitive-cell normalization and `excluded_gamma_zero_modes`. The mesh sum omits up to three exact Γ zeros. Verify that they are translations. Other zeros and any negative frequencies prevent thermal rows. Review the corresponding q points, modes and convergence before inferring a phase instability. The low-temperature rows approach the zero-point energy for positive modes. Compare `interpolation.error_ev` with your energy tolerance. If a requested harmonic mesh check fails after the transport tensor was read, `phono3py.status` is `blocked`. The retained tensor is diagnostic only. Recover the matching mesh and check the primitive lattice and hashes before reuse.

For finite-temperature volume effects, use `qha` with `vasp_parse_phonon`. Supply at least five strictly increasing `volume_points` for the same composition and unit-cell atom count. Each point carries `static_energy_ev` per cell and fixed-volume phonon arrays on the shared `temperatures_k` grid. `free_energy_kj_mol` is phonon Helmholtz free energy, while `entropy_j_mol_k` and `heat_capacity_j_mol_k` are per mole of the same cell. Use `eos=vinet`, `murnaghan`, or `birch_murnaghan`, and an optional signed `pressure_gpa`. The response reports equilibrium volume, Gibbs free energy, bulk modulus, thermal expansion, heat capacity at pressure, and Gruneisen curves. Declared imaginary modes block the fit. Missing arrays and mixed atom counts report their affected inputs. For a temperature whose fitted minimum falls outside the sampled volumes, the reply retains the fixed-volume energy samples and withholds the extrapolated equilibrium quantities. Static EOS and phonon-grid convergence remain separate checks. [Phonopy QHA API](https://phonopy.github.io/phonopy/qha.html)

```json mcp=vasp_parse_phonon case=phonon_qha
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/volume-series","qha":{"eos":"vinet","pressure_gpa":0,"temperatures_k":[0,300,600],"volume_points":[{"source_ref":"vol-95","volume_angstrom3":95,"static_energy_ev":-10.0,"unit_cell_atoms":2,"free_energy_kj_mol":[0,-0.1,-0.2],"entropy_j_mol_k":[0,0.01,0.02],"heat_capacity_j_mol_k":[0,20,20]},{"source_ref":"vol-100","volume_angstrom3":100,"static_energy_ev":-10.002,"unit_cell_atoms":2,"free_energy_kj_mol":[0,-0.1,-0.2],"entropy_j_mol_k":[0,0.01,0.02],"heat_capacity_j_mol_k":[0,20,20]},{"source_ref":"vol-105","volume_angstrom3":105,"static_energy_ev":-10.0,"unit_cell_atoms":2,"free_energy_kj_mol":[0,-0.1,-0.2],"entropy_j_mol_k":[0,0.01,0.02],"heat_capacity_j_mol_k":[0,20,20]},{"source_ref":"vol-110","volume_angstrom3":110,"static_energy_ev":-9.998,"unit_cell_atoms":2,"free_energy_kj_mol":[0,-0.1,-0.2],"entropy_j_mol_k":[0,0.01,0.02],"heat_capacity_j_mol_k":[0,20,20]},{"source_ref":"vol-115","volume_angstrom3":115,"static_energy_ev":-9.99,"unit_cell_atoms":2,"free_energy_kj_mol":[0,-0.1,-0.2],"entropy_j_mol_k":[0,0.01,0.02],"heat_capacity_j_mol_k":[0,20,20]}]}}}
```

若已有每个体积的 [phonopy mesh.yaml](https://phonopy.github.io/phonopy/output-files.html#mesh-yaml)，不必手抄热力学长表。各目录先跑 `weighted_mesh`，复核单位、虚频和 Γ 零模，再将每个 `mesh_review.source_sha256` 替换到下例。使用相对路径，不跟随软链接。温度点统一从 THz 频率重算；不同体积的有序元素、质量、网格、约化 q 点与权重必须一致。若因对称性改变而不一致，先导出同样的完整网格。需要筛查软模时统一设置 `qha.mesh_soft_mode_threshold_thz`。遇到 `retry_points` 只核对列出的来源，不能丢点拟合。

**原胞口径。** 确认每个 `static_energy_ev` 是该网格原胞的静态总能（eV），体积和原子数也按该原胞填，不能用位移超胞总能、每原子能或带压强的焓代替。工具核对晶格体积与原子数，但不验证静态能来源。只把声子 Helmholtz 自由能、熵与定容热容换算为 Phonopy 的摩尔单位，压强由 QHA 加一次。不要混入手填数组或 `force_series`。末端温度可用于数值差分；`outside_temperature_grid` 不提供外推。

```json mcp=vasp_parse_phonon case=qha_mesh_files
{"server": "vasp", "tool": "vasp_parse_phonon", "arguments": {"workdir": "/path/to/volume-series", "qha": {"temperatures_k": [0, 150, 300, 450, 600], "equilibrium_temperatures_k": [300, 750], "pressure_gpa": 1, "volume_points": [{"source_ref": "vol-18", "volume_angstrom3": 18, "unit_cell_atoms": 1, "static_energy_ev": -4.92, "mesh_file": "vol-18/mesh.yaml", "mesh_source_sha256": "1818181818181818181818181818181818181818181818181818181818181818"}, {"source_ref": "vol-19", "volume_angstrom3": 19, "unit_cell_atoms": 1, "static_energy_ev": -4.98, "mesh_file": "vol-19/mesh.yaml", "mesh_source_sha256": "1919191919191919191919191919191919191919191919191919191919191919"}, {"source_ref": "vol-20", "volume_angstrom3": 20, "unit_cell_atoms": 1, "static_energy_ev": -5.0, "mesh_file": "vol-20/mesh.yaml", "mesh_source_sha256": "2020202020202020202020202020202020202020202020202020202020202020"}, {"source_ref": "vol-21", "volume_angstrom3": 21, "unit_cell_atoms": 1, "static_energy_ev": -4.98, "mesh_file": "vol-21/mesh.yaml", "mesh_source_sha256": "2121212121212121212121212121212121212121212121212121212121212121"}, {"source_ref": "vol-22", "volume_angstrom3": 22, "unit_cell_atoms": 1, "static_energy_ev": -4.92, "mesh_file": "vol-22/mesh.yaml", "mesh_source_sha256": "2222222222222222222222222222222222222222222222222222222222222222"}]}}}
```

For a local finite-displacement series, supply the reviewed structure snapshot, integer supercell matrix, displacement distance, phonon sampling mesh, temperatures and imaginary-mode tolerance. Start with `mode=preflight` to obtain the static input geometries and their directory keys. After collecting each point, call with `mode=acceptance`. The reviewer binds the complete XML force frame to the generated geometry, electronic settings and POTCAR. Recover only directories listed in `retry_points`, or correct the reported method mismatch, then repeat. With `reuse_observations=true`, unchanged completed points can be reused. Compare multiple phonon meshes for the same force set and separately increase the displacement supercell. Mesh convergence of the free energy and convergence of the force constants are different checks. Keep the primitive cell, method and temperatures aligned for those comparisons. [Phonopy VASP workflow](https://phonopy.github.io/phonopy/vasp.html)

For a QHA volume scan from local VASP outputs, plan each volume with `native_force_series.operation=plan` and the same harmonic settings. Set `force_directory` to that volume's directory and `force_plan_sha256` to its plan digest. Collect each displacement under its planned name and the undisplaced input-cell energy under `static/`, with the same files used for a displacement. Each volume can carry its own `born_sha256` when using `born_file`. The collector checks the actual ordered elements, isotope masses, cell volume, static and force methods and the requested temperature grid before fitting. Recover the named volume and only the displacement paths listed in `retry_points`. The reply preserves the harmonic observations at the other volumes when a mode is imaginary or a file is missing.

Use `comparison_mesh` and `comparison_tolerance_ev_per_cell` to evaluate harmonic free-energy differences using the same FC2. Use `sensitivity` to compare equations of state, pressures in GPa and fits with one volume omitted. The QHA fit uses the sum of harmonic mode contributions at each volume, so it requires no frequency-branch correspondence across mode crossings. `equilibrium_temperatures_k` returns the target volume and sampled volume bracket at fitted temperatures or by linear interpolation inside the accepted temperature grid. A target outside the fitted interval or an unbracketed minimum requires additional calculations. For heat transport, use the target volume to prepare the relevant cell and compute the force constants there. The Phono3py result's `lattice_phono3py` supplies the artifact path, digest, unit and applicable solver selection for the electronic transport route. Add the electronic `material_id`, `electronic_source_sha256` and frame rotation there. [Phonopy QHA procedure](https://phonopy.github.io/phonopy/qha.html)

```json mcp=vasp_parse_phonon case=phonon_qha_collect
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/volume-series","qha":{"temperatures_k":[0,200,400,600,800],"force_series":{"unitcell_poscar":"POSCAR","supercell_matrix":[[1,0,0],[0,1,0],[0,0,1]],"displacement_angstrom":0.01,"mesh":[3,3,3],"imaginary_tolerance_thz":0.001,"enforce_acoustic_sum_rule":true,"reuse_observations":true,"masses_amu":[20,40]},"volume_points":[{"source_ref":"volume-1","force_directory":"v-1","volume_angstrom3":54,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},{"source_ref":"volume-2","force_directory":"v-2","volume_angstrom3":58,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},{"source_ref":"volume-3","force_directory":"v-3","volume_angstrom3":62,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},{"source_ref":"volume-4","force_directory":"v-4","volume_angstrom3":66,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},{"source_ref":"volume-5","force_directory":"v-5","volume_angstrom3":70,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"},{"source_ref":"volume-6","force_directory":"v-6","volume_angstrom3":74,"unit_cell_atoms":2,"force_plan_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}],"comparison_mesh":[2,2,2],"comparison_tolerance_ev_per_cell":0.001,"sensitivity":{"comparison_eos":["birch_murnaghan"],"comparison_pressures_gpa":[0.3],"leave_one_volume_out":true},"equilibrium_temperatures_k":[200,300,900]}}}
```

Add `equilibrium_transport` to match collected tensors to the QHA volume at each requested temperature. Use files relative to `workdir` and supply the Phono3py conductivity and cell hashes. The reader requires a native temperature in each conductivity artifact and checks its cell volume against the QHA target with `volume_tolerance_angstrom3`. It keeps the accepted rows, gives the reason for each missing or mismatched tensor and hands accepted references to `lattice_phono3py`. The volume check assumes the same cell convention and material, and the electronic consumer requires evidence for the Cartesian frame and material pairing. Each source may also provide `fixed_volume_phono3py` and `fixed_volume_angstrom3` to report the tensor difference between the QHA-selected cell and a fixed-volume artifact at the same temperature. This is a comparison diagnostic and does not replace mesh or force-constant convergence.

For a fixed-volume comparison, use the same material, Cartesian axes and cell convention. The reported volume comes from the bound primitive cell. An optional declared volume must match within that cell's tolerance. Check solver evidence, mesh and smearing before interpreting a difference. A failed comparison keeps the equilibrium tensor under `partial`. Correct the fixed-volume input and retry. Matching metadata alone cannot verify the material or axes.

```json mcp=vasp_parse_phonon case=phonon_qha_equilibrium_transport
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/transport-artifacts","qha":{"temperatures_k":[0,150,300,450,600,750],"volume_points":[{"source_ref":"volume-54","volume_angstrom3":54,"unit_cell_atoms":2,"static_energy_ev":-9.95,"free_energy_kj_mol":[0,0,0,0,0,0],"entropy_j_mol_k":[0,0,0,0,0,0],"heat_capacity_j_mol_k":[0,0,0,0,0,0]},{"source_ref":"volume-59","volume_angstrom3":59,"unit_cell_atoms":2,"static_energy_ev":-9.9875,"free_energy_kj_mol":[0,0,0,0,0,0],"entropy_j_mol_k":[0,0,0,0,0,0],"heat_capacity_j_mol_k":[0,0,0,0,0,0]},{"source_ref":"volume-64","volume_angstrom3":64,"unit_cell_atoms":2,"static_energy_ev":-10,"free_energy_kj_mol":[0,0,0,0,0,0],"entropy_j_mol_k":[0,0,0,0,0,0],"heat_capacity_j_mol_k":[0,0,0,0,0,0]},{"source_ref":"volume-69","volume_angstrom3":69,"unit_cell_atoms":2,"static_energy_ev":-9.9875,"free_energy_kj_mol":[0,0,0,0,0,0],"entropy_j_mol_k":[0,0,0,0,0,0],"heat_capacity_j_mol_k":[0,0,0,0,0,0]},{"source_ref":"volume-74","volume_angstrom3":74,"unit_cell_atoms":2,"static_energy_ev":-9.95,"free_energy_kj_mol":[0,0,0,0,0,0],"entropy_j_mol_k":[0,0,0,0,0,0],"heat_capacity_j_mol_k":[0,0,0,0,0,0]}],"equilibrium_transport":{"volume_tolerance_angstrom3":0.01,"sources":[{"temperature_k":300,"phono3py":{"kappa_file":"kappa.hdf5","thermal_conductivity_unit":"W/m/K","solver":"lbte","primitive_cell":{"phono3py_yaml":"phono3py.yaml","kappa_sha256":"0000000000000000000000000000000000000000000000000000000000000000","yaml_sha256":"0000000000000000000000000000000000000000000000000000000000000000","volume_angstrom3":64,"volume_tolerance_angstrom3":0.0001}}},{"temperature_k":600,"phono3py":{"kappa_file":"kappa.hdf5","thermal_conductivity_unit":"W/m/K","solver":"lbte","primitive_cell":{"phono3py_yaml":"phono3py.yaml","kappa_sha256":"0000000000000000000000000000000000000000000000000000000000000000","yaml_sha256":"0000000000000000000000000000000000000000000000000000000000000000","volume_angstrom3":64,"volume_tolerance_angstrom3":0.0001}}}]}}}}
```

```json mcp=vasp_task_family_check case=phonon_force_series
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/collected-displacements","task_family":"phonon","mode":"preflight","reuse_observations":true,"phonon_force_series":{"modeling_request":{"request_id":"si-phonon-scan","supercell_matrix":[[1,0,0],[0,1,0],[0,0,1]],"displacement_distance_angstrom":0.01,"source_structure":{}},"mesh":[1,1,1],"temperatures_k":[0,300],"imaginary_frequency_tolerance_cm1":0.01}}}
```

Use `native_force_series` to plan and solve a small local finite-displacement series. Give an unconstrained primitive VASP POSCAR in the ordering used for optional `masses_amu`. For a nonanalytic correction, provide both `born_file` and `born_sha256` with Born charges and dielectric tensor for the same primitive-cell convention. The optional `rta` block selects native phono3py single and paired displacements and fits second- and third-order force constants on the same supercell by default. Run each planned POSCAR as a static force calculation at the same electronic settings. Collect POSCAR, CONTCAR, INCAR, KPOINTS, POTCAR, OUTCAR and vasprun.xml in its returned `disp-*` directory. Repeat with `operation=solve` and the returned `plan_sha256`. Recollect the points listed in `retry_points` and keep the numeric order. Inspect the acoustic sum residual and signed frequencies before interpreting the DOS, heat capacity or conductivity. The harmonic quantities use one mole of input cells, which should be primitive for primitive-cell normalization. Assess mesh, supercell displacement range, broadening, temperature resolution and applicability to the material separately. [Phono3py workflow](https://phonopy.github.io/phono3py/workflow.html)

```json mcp=vasp_parse_phonon case=phonon_native_force_series
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/local-force-series","native_force_series":{"operation":"plan","unitcell_poscar":"POSCAR","supercell_matrix":[[1,0,0],[0,1,0],[0,0,1]],"displacement_angstrom":0.01,"mesh":[2,2,2],"temperatures_k":[0,300],"dos_sigma_thz":0.2,"imaginary_tolerance_thz":0.001,"enforce_acoustic_sum_rule":true,"rta":{"cutoff_frequency_thz":0.01,"sigma_thz":0.2,"temperatures_k":[300,600],"cartesian_direction":[1,1,0]}}}}
```

For different FC2 and FC3 ranges, set `harmonic_supercell_matrix` and collect the additional `harmonic-disp-*` points. The solver returns harmonic results when only the FC3 collection is incomplete. Set `subtract_residual_forces=true` if you have matching undisplaced static calculations. The plan then includes a reference per supercell, and the solver subtracts its ordered eV/Å forces and reports their scale. Compare the reported electronic meshes and step lengths along each reciprocal basis vector before interpreting the fit. A failed displacement returns the planned POSCAR and static INCAR overrides for the affected directory.

Specify `q_path` as labeled segments in reduced coordinates of the input primitive reciprocal basis. Distances include 2π, in Å⁻¹. With a reviewed BORN file, radial segments from Γ give the directional nonanalytic limit along each segment. Inspect signed frequencies on both the path and the integration mesh before using harmonic thermodynamics. Use `rta.solver=lbte` for direct LBTE on a small mesh. The result includes an HDF5 with the LBTE and companion RTA tensors. Reuse `readback_arguments` as the `phono3py` block for a call rooted at `CHEM_COMPUTE_EVIDENCE_ROOT`. It binds the HDF5 and its primitive-cell metadata and permits temperature selection and a Cartesian projection. Optional `comparison_meshes` reuses the same force constants at identical temperatures and reports the maximum spectral norm of the tensor differences against `comparison_tolerance_w_m_k`. This is a finite comparison at the chosen broadening and force-constant range. [Phono3py options](https://phonopy.github.io/phono3py/command-options.html)

```json mcp=vasp_parse_phonon case=phonon_native_separate_cells
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/local-force-series","native_force_series":{"operation":"plan","unitcell_poscar":"POSCAR","supercell_matrix":[[1,0,0],[0,1,0],[0,0,1]],"harmonic_supercell_matrix":[[2,1,0],[0,1,0],[0,0,1]],"subtract_residual_forces":true,"reuse_observations":true,"displacement_angstrom":0.01,"mesh":[2,2,2],"q_path":[{"start":[0,0,0],"end":[0.5,0,0],"points":3,"labels":["Gamma","X"]}],"temperatures_k":[0,300],"dos_sigma_thz":0.2,"imaginary_tolerance_thz":0.001,"enforce_acoustic_sum_rule":true,"rta":{"solver":"lbte","cutoff_frequency_thz":0.01,"sigma_thz":0.2,"temperatures_k":[300,600],"cartesian_direction":[1,1,0],"comparison_meshes":[[3,3,3]],"comparison_tolerance_w_m_k":0.05}}}}
```

For phono3py transport output, pass a collected HDF5 file through `phono3py`. The reader accepts the `kappa` dataset as six Voigt components or one symmetric 3×3 tensor per temperature and reports tensors in the caller-declared `W/m/K` unit. Bind `expected_mesh` and `expected_temperature_k` when the preparation receipt contains them. A present `gamma` dataset is reported as scattering-rate evidence without interpreting its units. The result remains a transport-output review and does not establish convergence with respect to mesh, cutoff, interaction strength, isotope model or boundary scattering.

```json mcp=vasp_parse_phonon case=phono3py_transport
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/collected-phono3py","phono3py":{"kappa_file":"kappa-m111.hdf5","thermal_conductivity_unit":"W/m/K","expected_mesh":[11,11,11],"expected_temperature_k":[300,600]}}}
```

To review transport at selected temperatures, supply exact HDF5 temperatures and a Cartesian direction. The directional conductivity is the tensor projection along the normalized direction. For ordinary phonon LBTE, `solver=lbte` requires the companion `kappa_RTA` dataset and returns `kappa`. With `solver=rta` the tool selects the companion. A lone `kappa` can be read with the solver omitted and leaves the solver unverified. Select the intended smearing file with `expected_sigma_thz` and optionally `expected_sigma_cutoff_width`. Explicit null requires that the corresponding dataset be absent. Bind the primitive volume using the hashes of the reviewed HDF5 and `phono3py.yaml`. If the selection or hash fails, recover the intended aggregate file and matching YAML. The two digests record the caller's pairing. Supply `harmonic_mesh` with the digest of `mesh.yaml` to compare the primitive lattice and flag imaginary, soft or above-bound frequencies at the sampled q points. A blocked harmonic review still shows the native conductivity values. Review the force-constant setup, solver provenance and transport convergence separately. [phono3py LBTE output](https://phonopy.github.io/phono3py/direct-solution.html)

```json mcp=vasp_parse_phonon case=phono3py_selected
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/collected-phono3py","phono3py":{"kappa_file":"kappa-m111111-s0.1.hdf5","thermal_conductivity_unit":"W/m/K","expected_mesh":[11,11,11],"select_temperature_k":[600],"cartesian_direction":[1,1,0],"solver":"lbte","expected_sigma_thz":0.1,"expected_sigma_cutoff_width":3,"primitive_cell":{"phono3py_yaml":"phono3py.yaml","kappa_sha256":"0000000000000000000000000000000000000000000000000000000000000000","yaml_sha256":"0000000000000000000000000000000000000000000000000000000000000000","volume_angstrom3":24,"volume_tolerance_angstrom3":0.0001},"harmonic_mesh":{"source_sha256":"0000000000000000000000000000000000000000000000000000000000000000","soft_mode_threshold_thz":0.1,"maximum_frequency_thz":20,"lattice_tolerance_angstrom":0.00001}}}}
```

For a damaged chunked conductivity file with readable metadata, pass explicit `select_temperature_k` values and enable `allow_partial_temperatures`. Each readable row retains its native temperature and conductivity in W/m/K. Use `retry_temperatures` to locate the affected rows, recollect the aggregate HDF5 and retry against the new digest. The digest in a partial result identifies the file as read, including any damaged bytes. File-level errors and mismatched reference hashes still block the requested review. [h5py chunk filters](https://docs.h5py.org/en/stable/high/dataset.html#fletcher32-filter)

```json mcp=vasp_parse_phonon case=phono3py_partial
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/collected-phono3py","phono3py":{"kappa_file":"kappa.hdf5","thermal_conductivity_unit":"W/m/K","select_temperature_k":[600,400,300],"allow_partial_temperatures":true}}}
```

Use `configuration_statistics` for distinct configurations of the same cell with reviewed free energies referenced at the same temperature and standard state. Supply each degeneracy once. Results include each state's population, the ensemble free energy and entropy from mixing those configurations. Correct the references or duplicate state IDs and repeat the analysis if the state set is invalid.

```json mcp=vasp_parse_phonon case=configuration_statistics
{"server":"vasp","tool":"vasp_parse_phonon","arguments":{"workdir":"/path/to/collected-phonons","mesh_temperatures_k":[0,300],"configuration_statistics":{"temperature_k":300,"reference_ref":"reviewed-same-cell-300K","states":[{"id":"a","source_ref":"a:free-energy","free_energy_ev_per_cell":0,"degeneracy":1},{"id":"b","source_ref":"b:free-energy","free_energy_ev_per_cell":0,"degeneracy":3}]}}}
```

```json mcp=vasp_parse_vasprun case=ionic_frames
{"server":"vasp","tool":"vasp_parse_vasprun","arguments":{"path":"/path/to/vasprun.xml","ionic_steps":[1],"compare_local_outputs":true,"force_groups":{"active_region":[1]}}}
```

仅有完整 OUTCAR 和 vasprun.xml 也可以按上例回读。`last_complete_ionic_frame` 给出 XML 最后闭合计算步的晶胞、分数坐标和原始力（eV/Å），按 `ordered_species` 排列。查看 `output_crosscheck.frame_alignment` 的步号、力表行号、周期最小像位置偏差和 OUTCAR 电子及离子停止标记。`matched` 只说明两份输出的该步相符，不是任务验收。缺少 OSZICAR 或约束文件时，不必为了查看原始力补造文件；完整交叉核验仍有缺口，不能把原始力当作可动区受力。XML 被截断时仅将已闭合的前一步作为历史观测，不当作末态或重启文件。

核对 `output_crosscheck.method_check`。若同目录有原 INCAR，查看 `source_sha256.INCAR` 与实际提交是否一致。出现 `method_setting_mismatch` 时先核对来源、位点顺序和参数，再用同次回收的完整文件重评。只读到 XML 帧、未核实输入时保留观测，暂缓阶段继承。

## 缺陷与收敛序列

原胞或超胞 POSCAR 已含部分方向冻结、希望只选一个母位点时，先调用
`structure_build_dopant`，或用 `structure_build_defect` 生成空位或替位。
以下示例在已有表面第 2 行替换为 O，母结构和输出目录按研究体系指定：

```json mcp=structure_build_dopant case=partial_defect_source
{"server":"structure","tool":"structure_build_dopant","arguments":{"structure_path":"/project/POSCAR","site_index":1,"dopant_symbol":"O","output_path":"/project/doped.vasp"}}
```

给 `vasp_recommend_task_settings` 传 `workdir="/project"`、`task_family="relax"` 或
`"static"`、实际 `periodic_boundary_flags` 和目标采样间距。将 `defect_source.parent_path`
设为原文件 `"POSCAR"`，`defect_source.builder_receipt` 填上一步的完整 `builder_receipt`；
不要重复填输出路径、复制坐标或指定底层冻结。工具根据原文件和回执重建元素分组，
按生成文件逐行核对坐标和冻结标记。核对 `modeling_source.source_indices` 与建模的
`output_to_parent_indices` 一致；替位后的行号是 `modeling_source.defect.output_index`，
空位则为 null。磁矩和赝势按**新文件**的行序和元素块指定。该回执不声明电荷态。

已有 `vasp_modeling_defect_candidates` 的中性空位或替位候选时，将选中的完整
`candidates[i]` 原样交给 `vasp_recommend_task_settings.modeling_candidate`，
指定本地 `workdir`、`task_family="relax"` 或 `"static"`。用
`modeling_source.defect.site_index` 对照母结构的行号，用
`modeling_source.source_indices` 核对每行 POSCAR 的来源编号，均从 0 开始。
空位移除后原行号不能直接用于新结构。母位点是生成器声明，不代替核对原始结构。

将 `application_plan.preview_parameters` 与新目录的 `workdir` 一起传给
`vasp_input_bundle_compile`。不重排原子，不重选冻结层。替位后同一元素可能
分成多个块，例如 Cu、Ni、Cu，按实际分块核对 POTCAR 顺序、磁矩和各类元素参数。
若指定了 `potential_mapping`，同一元素的每个块都须与声明相符。若已有部分数据集的
结束标记而总数不匹配，重新核对拼接来源，勿将仅有标题的顺序核对视为完整赝势验收。
带电候选不走中性预览；电荷、电子数和修正方案须单独核对。
仅生成输入不能证明缺陷形成能、位点占据或催化活性。

显式启用 LDAU 时，先看编译预览的 `species_settings.blocks`，落盘后用
`vasp_validate_input_set.input_settings.species_settings` 回查，无需重录参数。
每行对应一个 POSCAR 物种块；`atoms_1based` 与 `magmom_components_1based` 是含首尾的区间，
后者按展开重复记号后的分量计数，非共线每原子三个分量。
LDAUL/U/J 各按块核对，未填的不推断。以下四原子、三块的数值仅用于检验对应关系，
并非 U 值建议。即使长度正确，也须根据原子来源确认取值；未读 POTCAR 时未验证实际势顺序。

```json mcp=vasp_input_bundle_compile case=repeated_ldau_groups
{"server":"vasp","tool":"vasp_input_bundle_compile","arguments":{"workdir":"/project/relax","task_family":"relax","poscar_content":"Fe O Fe\n1\n6 0 0\n0 6 0\n0 0 6\nFe O Fe\n1 2 1\nSelective dynamics\nDirect\n0 0 0 F F F\n.3 .3 .3 F F T\n.5 .5 .5 T T T\n.8 .8 .8 T T T\n","defer_potcar":true,"kpoints":[3,3,3],"incar_overrides":{"ISPIN":2,"MAGMOM":"5 2*0 -5","LDAU":".TRUE.","LDAUTYPE":2,"LDAUL":"2 -1 2","LDAUU":"4 0 5","LDAUJ":"3*0"}}}
```

Use `method_readback` to compare explicit reviewed tags to INCAR at preflight and OUTCAR at acceptance. A missing echo remains a blocker for a requested tag. Recover the matching input and output of the specific attempt. Review each restart directory separately if the log contains more than one run.
In a static defect pair, check the executed settings for both defect and pristine energies before interpreting formation energy. Hubbard arrays, spin axes and other supported method echoes must agree where both logs report them. A charged defect still needs a documented correction and the corresponding band-edge reference.

For neutral vacancy sites, use the same pristine POSCAR and static OUTCAR under each directory's `bulk/`. Save each `structure_build_defect` response as `defect.json` beside its unchanged static POSCAR. With `formation` and `compare_static`, inspect the replayed zero-based parent sites and TOTEN differences in meV per supercell. The shared oxygen reservoir cancels for equal counts. The example uses a synthetic O₂ energy of −10 eV, hence −5 eV per O added to the defect-minus-parent energy for a single vacancy. Replace it with a reviewed reference before interpreting individual formation energies. Input replay does not verify the actual run geometry or relaxed-site stability. If receipts or parent hashes disagree, inspect the individual pairs and recover the original inputs; do not relabel relaxed structures to match.

```json mcp=vasp_task_family_check case=vacancy_sites
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/vacancies","task_family":"defect","series_directories":["A","B"],"compare_static":true,"formation":{"pristine_directory":"bulk","chemical_potentials_ev":{"O":-5},"chemical_potential_set_ref":"synthetic:half-O2","reference_state_refs":["synthetic:O2"],"charge_state":0}}}
```

For a charge-state envelope, bind the pristine EIGENVAL and OUTCAR to the collected reference with `charge_scan.band_edge_evidence`. Use the occupancy convention for the actual calculation and compare the fundamental gap and VBM in eV. Replace the digests in the example with those from the reviewed reference. A mismatch identifies the charge-state directory whose reference files need recovery. With `dielectric_reference`, the tool compares the tensor declared for the external correction to the reviewed DFPT tensor in the requested response convention. A tensor mismatch requires checking the correction input and the collected DFPT run. The formation energies carry the externally supplied correction terms. Their numerical validity still requires the correction calculation and its reference evidence.
For a finite-size correction, add `finite_size_evidence` with the correction model, source reference, dielectric tensor and supercell lengths. The series must use the same lattice for every charge state. The lengths must agree with that lattice, and the tensor must agree with a supplied DFPT reference. For an independently listed potential-alignment term, set `potential_alignment` on the same evidence block with the potential-zero reference and the zero-based term index for every charged state. The sign convention is the one giving the correction contribution `q * delta_v_ev`. Keep alignment inside the model term if the correction method already accounts for it and omit the separate alignment block. Mismatches identify which external evidence to check. The physical correction and extrapolation to infinite supercell size still require separate calculations. Use `relation=equal` in `phase_constraints` for the host chemical-potential equality and the default upper bound for competing phases. [Freysoldt et al.](https://doi.org/10.1103/PhysRevLett.102.016402)

```json mcp=vasp_task_family_check case=defect_band_edges
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/defect-series","task_family":"defect","series_directories":["neutral","plus"],"formation":{"pristine_directory":"bulk","chemical_potentials_ev":{"H":-2},"chemical_potential_set_ref":"reservoir","reference_state_refs":["H2"],"charge_state":0,"fermi_level_ev":0.5,"valence_band_max_ev":0.1},"charge_scan":{"band_gap_ev":2,"band_edge_ref":"bulk:band-edges","chemical_bounds_ev":{"H":[-3,-1]},"states":{"neutral":{"charge_state":0,"correction_terms_ev":[0],"correction_evidence_refs":["fnv:1"]},"plus":{"charge_state":1,"correction_terms_ev":[0.1,0.1],"correction_evidence_refs":["fnv:1","far-field:plus"]}},"band_edge_evidence":{"eigenval_sha256":"0000000000000000000000000000000000000000000000000000000000000000","pristine_outcar_sha256":"0000000000000000000000000000000000000000000000000000000000000000","occupancy_cutoff":1,"tolerance_ev":0.001},"dielectric_reference":{"path":"vasprun.xml","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000","response":"electronic_plus_ionic","tensor_used":[[5,0,0],[0,7,0],[0,0,9]],"absolute_tolerance":0.00001},"finite_size_evidence":{"correction_model":"freysoldt-extended-v1","source_ref":"fnv:1","dielectric_tensor":[[5,0,0],[0,7,0],[0,0,9]],"cell_lengths_angstrom":[5,5,5],"potential_alignment":{"reference_ref":"bulk:potential-zero","tolerance_ev":0.000001,"states":{"plus":{"delta_v_ev":0.1,"correction_term_index":1,"source_ref":"far-field:plus"}}}}}}}
```

```json mcp=vasp_task_family_check case=planned_method
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/collected-hse","task_family":"hse","method_readback":{"LHFCALC":"T","HFSCREEN":"0.2","AEXX":"0.25"}}}
```

For paired small-strain elastic candidates on a tilted cell, use one or two positive
engineering amplitudes (at most 0.02). Each gives ± pairs, negative first, in
xx, yy, zz, yz, xz, xy order. The shear amplitude is **twice** the symmetric
off-diagonal tensor entry. The example creates 24 candidates, not VASP jobs.

```json mcp=vasp_modeling_elastic_strains case=paired_cartesian
{"server":"vasp","tool":"vasp_modeling_elastic_strains","arguments":{"request_id":"cu-strain","source_structure":{"structure_id":"Cu-primitive","species":["Cu"],"lattice_angstrom":[[0,1.8,1.8],[1.8,0,1.8],[1.8,1.8,0]],"fractional_coordinates":[[0,0,0]],"pbc":[true,true,true],"constraints":[],"atom_identity":[{"source_index":0,"parent_source_index":null,"element":"Cu","role":"unspecified","constraint_identity":"free"}],"content_sha256":"1cff670e3baba103a2de7cc539f51085bbf60e96791691109c1eb1ff2b94bc31"},"deformation_convention":"cartesian","strain_matrices":{"paired_cartesian_amplitudes":[0.005,0.01]}}}
```

Reuse the arguments or `expanded_modeling_request` for the static elastic series
with the unstrained host. For manual fitting use `strain_design[].strain_tensor`
in candidate order with matching tensile-positive stress changes in GPa,
not the full gradients. Compare the response at each amplitude before reporting
a linear fit. See [elastic conventions](scientific-operations.md#elastic-matrix-conventions).

To use a local collection without copying stresses, pass the same arguments under
`elastic_stress_series.modeling_request` to `vasp_task_family_check` with
`task_family="elastic_eos"`, `backend="local"` and a `workdir`. Set
`mode="preflight"` first. Each point returns a POSCAR and static INCAR
overrides for input review; this does not write inputs or submit jobs.
Keep the host in `host/` and each deformation under its exact `candidate-NNN/`
key. In `mode="acceptance"` each needs POSCAR, INCAR, KPOINTS, local POTCAR,
CONTCAR, OUTCAR and vasprun.xml (or .gz). The fit uses final XML compressive
kbar × −0.1 and subtracts the host stress. Review `retry_points` and
`fixed_settings_by_point` if incomplete or inconsistent. After repairs,
`reuse_observations=true` can reuse unchanged points with an evidence root.
Two amplitudes return separate fits as well as the joint fit. No fit by itself
confirms linearity, a stress-free host, convergence or stability.

For an already analyzed `vasp.elastic-lifecycle.v1` plan, use its exact
`plan_id` from `chem_compute_research_list_plans`, **not** a scheduler job ID.
Use the project root as `workdir` and replace the entire modeling request with
the ID. Example (substitute the saved project and plan):

```json mcp=vasp_task_family_check case=elastic_plan_readback
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"task_family":"elastic_eos","workdir":"/project","backend":"local","mode":"acceptance","elastic_stress_series":{"plan_id":"research-plan.example123"}}}
```

This reads the saved analysis attempt and verifies its digest, ordered source
observations and fit input. It does not reread live calculations, contact a queue
or re-fit the data. Check `analysis_attempt_id`, `analysis_record_sha256` and
`plan_status` separately from tool success. The archive is historical evidence,
not proof that files have not changed. A selected preflight recovers the original
static method arguments without inheriting paths or execution authorization.
Use a fresh destination and review the potential choice and settings before
compiling a replacement; use the local collection route to inspect new results.

Save `stiffness_csv` and `points_csv` as UTF-8 without rewriting the
line endings. The GPa matrix identifies its fit and the second table by SHA-256.
The second table links the original stresses, engineering strains and signed
residuals to structure, XML and OUTCAR hashes. For a suspicious point, first
inspect `stress_review_order` (largest absolute component first, only when the
other samples still span six directions). This is not a rejection rule: a ± pair
can tie and exactly six directions cannot test their own residuals. Check both
signs, the host and cutoff/mesh convergence. To preview only the relevant
inputs set `mode="preflight"` and e.g. `point_keys=["host","candidate-006","candidate-007"]`
inside `elastic_stress_series`. Recheck all points together after repair.
No CSV, job directory or submission is created by this read-only tool.

For a fixed-geometry convergence scan without reference structures, use the local
POSCAR shortcut in the runbook (`local_mesh_scan`; ≤10,000 atoms, ≤8 MB). Supply `structure_path`
(absolute or relative to the series workdir) and the three physical
`periodic_boundary_flags` instead of a snapshot or manually transcribed masks.
Use `expected_settings.mesh` for an encut scan or `expected_settings.ENCUT`
for a kpoints scan. For encut_kpoints, supply a request_id and
`values={"encut":[400,450],"kpoints":[[3,3,3],[5,5,5]]}` plus a positive
`interaction_tolerance_ev_per_atom`. For a chain or sheet all three scans require
a full-rank supercell and one unshifted point per vacuum axis. For example,
a chain periodic along b can use `[[1,3,1],[1,5,1]]` for the cross scan
and a separate `encut` scan at fixed `expected_settings.mesh=[1,5,1]`.
A boxed molecule supports only `encut` at `[1,1,1]`. These scans test
sampling and cutoff, not vacuum convergence. Fixed settings carry over to each preview. The default mesh is
Gamma centered with zero shift; use `scheme="Monkhorst"` or an explicit
`shift` inside expected_settings to change it. Keep the source file unchanged
and check point keys before writing any individual bundle. A CONTCAR here is
a geometry source only, not evidence of convergence.

On acceptance, `points[].structure_sha256` identifies the modeling snapshot
(including its ID); it is not the byte hash of the input file. Use only
`structure_source.expected_structure_sha256` for that pin. A failed point
can carry preview arguments for the same key. Check the prior method,
potentials and settings before reusing them in a new directory; without the
fixed mesh or cutoff, see `preview_unavailable`. Do not overwrite a prior run.

For a convergence series using snapshots, discover `vasp_task_family_check` and supply a complete `modeling_request.source_structure` in the same atom order. Replace all paths, values and tolerances for the study.

For a cutoff scan, give `values` in eV and tolerance in eV per atom. VASP can report the executed cutoff as `ENMAX` within the XML parameters. Compare `executed_scan_settings.ENCUT` to the requested point and collected INCAR. This is separate from an individual potential's recommended cutoff. Recover mismatched INCAR and XML before reusing a point. A single point cannot establish a plateau.

For a fixed geometry with partial constraints, pass `selective_dynamics_flags` as one row of three booleans per atom in direct lattice directions. The example fixes the first Si and permits the second to move along a only. In `source_structure.constraints`, include only fully fixed atoms, here `[[0]]`. Omit the flags for an unconstrained structure. This option covers encut, kpoints and encut_kpoints without surface reference generation. Compare the returned flags separately from the snapshot hash. Check both POSCAR and CONTCAR on a mismatch.

```json mcp=vasp_task_family_check case=cutoff_readback
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/collected-series","task_family":"convergence","mode":"acceptance","reuse_observations":true,"modeling_request":{"request_id":"si-cutoff","axis":"encut","values":[350,400,450],"selective_dynamics_flags":[[false,false,false],[true,false,false]]},"analysis_parameters":{"policy":"static-specialized-series.v1","tolerance_ev_per_atom":0.001}}}
```

This EOS preflight uses cell volumes in Å³ and an energy residual tolerance in eV per cell.

```json mcp=vasp_task_family_check case=convergence
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/collected-series","task_family":"convergence","mode":"preflight","modeling_request":{"request_id":"series-test","axis":"volume","values":[140,145,150,160,170,175,180]},"analysis_parameters":{"policy":"static-specialized-series.v1","eos_model":"birchmurnaghan","max_fit_residual_ev":0.00001}}}
```

Preflight returns the planned `points` with each point's `input_bundle_arguments` and structure hash. Supply the remaining method settings from the study when preparing those inputs. For a workdir containing collected outputs, use `mode="acceptance"` with the same request. The static reader uses Pymatgen's corrected XML sigma-to-zero energy and compares the same energy from OUTCAR when present. Check `ready_points` and `retry_points`. A retry row carries its blocker and planned input. Reconcile the affected task, recover its missing or invalid artifacts through the bound task, then repeat acceptance with `reuse_observations=true` to reuse eligible unchanged points. Check the EOS fit residual, bracketed volume and bulk modulus in GPa. For cutoff and mesh scans, review the plateau against the requested observable and its units. Keep the outcome at its reported scientific qualification ceiling.

已有一条刚性高度扫描时，可单独读三列，不走执行流程。高度沿离开表面的方向严格递增（Å）；同一晶胞、基底、构型和方法，整组吸附物沿同一轴刚性移动。输入与力一致的能量（VASP 有展宽时核对 TOTEN，勿混用外推能量）和所有吸附物原子**原始力的法向投影之和**，正号指向增高方向。不要用约束后的零力、最大原子力或不同弛豫构型代替。下面是解析抛物线例，两个容差均为示例，不是通用收敛标准。

```json mcp=vasp_task_family_check case=rigid_height
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/scan","task_family":"convergence","modeling_request":{"axis":"height","values":[1.8,2,2.1],"energy_ev":[-0.96,-1,-0.99],"normal_force_ev_per_ang":[0.4,0,-0.2]},"analysis_parameters":{"policy":"rigid-height-series.v1","force_tolerance_ev_per_ang":0.01,"derivative_tolerance_ev_per_ang":0.01}}}
```

查看 `details.points` 的 F + dE/dz（非等距三点差分）和 `local_minima`：只有内点能量极小、两侧力指向极小、中心弱力且差分一致时才列作候选。粗网格也可能造成偏差，先复核符号、单位和能量定义，再按 `refine_interval_angstrom` 或 `restoring_force_intervals_angstrom` 补点。边界极小按 `minimum_edges` 提示扩展或细分，注意近端碰撞和远端周期像。弱力平尾不证明已分离。工具不核验源文件或横向力；候选仅作弛豫初猜，不是吸附能或稳定性结论。

The public `chem_compute_research_orchestrate` recipe `vasp.convergence-lifecycle.v1` accepts the same modeling and analysis inputs plus execution settings. Use `execute=false` to inspect the generated stage graph. For a bound authorized workflow, reconcile an interrupted stage with its saved receipt before advancing. The final stage requires a plateau or an acceptable EOS fit. If the result calls for more points or reports incomparable settings, retain the analysis receipt and resolve the science or method before proceeding.
Use `analysis_parameters.expected_settings` for supported fixed settings in a convergence series. If points use different Hubbard formalisms or spin axes, review `differing_settings` and `comparable_point_groups`. Recover or recompute the affected point under the reviewed settings before interpreting the plateau or EOS fit.
Use `maximum_reciprocal_spacing_inv_angstrom` when comparing cells with different size at a declared reciprocal-space resolution. Supply three bounds for `|b_i|/N_i` in Å⁻¹, using null for an unrestricted direction. The reciprocal basis includes 2π. Bounds apply to scan structures and same-cell clean references. A separately sampled bulk or gas reference keeps its own mesh. Review `reciprocal_spacing_mismatches` before reusing a selected point.

Use `expected_settings` in `analysis_parameters` to check fixed settings against the actual readback. Leave the scanned ENCUT or mesh out of that map. For vacuum or layer scans give lengths in Å. Build a layer scan from the repeat unit without vacuum. For cutoff, mesh, vacuum, thickness and supercell scans, the minimum number in `details.refinement` assumes that added values stay within the measured trailing range and the tolerance. `max_additional_values` sets the budget in distinct scan values. Surface and adsorption references can require several calculations per value. The review leaves the choice of refinement values and any execution with the caller.

When a retry row identifies `review_artifacts`, inspect those files for the bound point and use the project's scoped collection request if copies are missing or incomplete. The list can include both sources of a disagreement. Reuse scans validate file identity across processes. A tolerance or budget change can be reviewed using the same observations. Request selected result fields when only the fit, retry list or replay counters are needed.

Check each successful point's `executed_scan_settings` for the cutoff and k mesh read from XML. A collected INCAR conflicting with a checked XML method tag requires recovery of the corresponding point. For static scans without paired surface references, `comparable_point_groups` and `differing_settings` identify groups and method differences when a joint fit or plateau is blocked. When planned points are incomplete, `details.recovery` identifies their values and the number of artifact sets to recover. The refinement budget applies to additional values.

For a cutoff–mesh interaction check at fixed geometry, supply the structure snapshot and use the following local acceptance example with the same tool. Preflight orders the four corners by cutoff, then mesh. Compare cutoff shifts at both meshes, mesh shifts at both cutoffs, and their mixed difference in eV/atom. A failed corner identifies one required observation. A complete rectangle outside tolerance leaves the number of further refinements unknown. Use separate scans for vacuum, thickness and supercell changes. Compare `reciprocal_mesh_spacing_inv_angstrom` across cells before interpreting the same integer mesh as the same sampling density.

```json mcp=vasp_task_family_check case=cutoff_mesh
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/cutoff-mesh","task_family":"convergence","mode":"acceptance","reuse_observations":true,"modeling_request":{"request_id":"cutoff-mesh","axis":"encut_kpoints","values":{"encut":[400,500],"kpoints":[[2,2,1],[4,4,1]]}},"analysis_parameters":{"policy":"static-specialized-series.v1","tolerance_ev_per_atom":0.002,"interaction_tolerance_ev_per_atom":0.001,"max_additional_values":1}}}
```

联合扫描用 `points[].energy_ev`（`energy_kind=e_0_energy`，每个模拟胞的零展宽能量），
不是 `electronic_free_energy_ev`。按 `details.shift_pairs_from_to` 逐对检查：
每项为末点减起点、再除以原子数。截断能变化依次用 000→002、001→003，
网格变化用 000→001、002→003。交互项是密网格上的截断能变化减去疏网格上的变化。
不存在统一的“最后一点”参考。两级都满足容差只给 `review`，不等于已选定收敛参数。
独立单轴扫描要核对至少三点的剩余能量极差，最后两点相同不能排除振荡。

Archived local convergence points can use `vasprun.xml.gz` in place of the plain XML. The reported SHA-256 covers the compressed bytes. The XML framing check hashes those bytes in the same pass. A cold point separately reads XML for Pymatgen interpretation. `replay.artifact_hash_bytes_read` measures bytes from provenance hashing, including the framing pass. Check the returned artifact name when collecting a damaged archive. Keep OUTCAR plain for live monitoring and final review.

An `encut_kpoints` scan can be the primary review alongside independent `axis_checks` such as cutoff and vacuum. Supply each check's own `values` and `tolerance` and optionally its `max_additional_values`. Use the returned `missing_steps` to find the unresolved axis, then recover the listed points under its subdirectory.

For receipt-bound acceptance, add `input_sha256_by_point` to the convergence arguments or to an individual `axis_checks` entry. For that scan, map every point key, including reference keys when present, to prepared hashes for POSCAR, INCAR, KPOINTS and POTCAR. A digest mismatch identifies the input to recover under `review_artifacts`. Successful points retain the input binding alongside XML readback.
For receipt-bound, fixed-geometry cutoff or mesh scans, the verified POTCAR
file hash is also compared across points. Distinct hashes with the same XML
titles produce `incomparable_settings`; inspect `comparable_point_groups`
and `differing_settings`. This flags unverified equivalence, not proof of
different physics. Do not re-label an existing receipt to make it match.
Unbound scans do not verify POTCAR bytes.

## 表面热力学与振动

Use the area of the two exposed faces for surface energy and the number of reference molecules for adsorption energy. For paired clean references, carry the ordered atom map and the independently relaxed structure into the review. Use the frozen and relaxed results with their deformation term. Check comparable spin constraints, solvent and field settings before applying thermal or reservoir shifts. The surface and adsorption formulas here use fixed-charge energies. For adsorption CHE, supply the actual temperature, voltage scale, standard-state reference and stoichiometry. The path handoff carries the static sigma-to-zero energy and a separately named TOTEN reference for NEB comparison.

同母体覆盖度对照：用 `vasp_modeling_adsorbate_candidates` 在同一超胞内指定 `coverage_fractions`。例如 2×2 板层、4 个未约化顶位，`[0,0.25,0.5]` 对应裸面、1 粒、2 粒；先检查实际返回的位点数、碰撞排除与未枚举数。逐一将非零覆盖候选的 `structure` 用作 `modeling_request.source_structure`。`adsorbate_indices_1based` 按该快照的行序选全部吸附物，与 `atom_identity` 中明确的角色核对；没有角色时需自行核实。检查生成的 clean 结构与对应裸面是否匹配，基底几何或约束不同时不能直接借用裸面能量。

若遇 `adsorbate_selection_leaves_covered_reference`，检查是否把低覆盖度的行号沿用到了高覆盖度。只选其中一粒会在参考面留下另一粒。研究额外吸附一个 CO 时，另核对同基底、同胞、同设置下的两个覆盖态与同一分子参照，算 E(2CO*) − E(CO*) − E(CO)；仅当裸面和分子参考相同时，才等于两次每胞吸附能差之差。

在 `vasp_task_family_check` 的 `task_family=convergence`、`observable=adsorption_energy` 下，按 `details.components[].adsorption_energy` 核算。对同一基底和分子参考，`ev_per_molecule` 是平均吸附能，不是加下一粒的增量；`ev_per_cell` 是扣除对应裸面和全部分子参考后的每胞差。此处归一的是静态吸附能差，不是总能、表面能或自由能。按投影面积 A = |a × b|（Å²）比较看 `ev_per_projected_angstrom2`；仅在明确 `adsorbed_faces` 后才按 A × 面数给出 `ev_per_adsorbed_angstrom2`，双面均值不能区分两面的贡献。确认实际吸附面、裸面参考 frozen/relaxed 和采样密度一致。用 `axis=supercell` 重复整块吸附态不会降低覆盖度；要比较不同覆盖度，分别准备改变分子数或只扩大裸面后再放分子的结构。静态能量密度不是指定温压或电位下的相稳定性。

Set `reuse_observations=true` for repeated surface or adsorption thermal reviews. The tool checks each selected role's geometry and recomputes the thermal terms for the requested temperature. Read `free_energy.frequency_replay` to identify which frequency logs were read. A changed frequency reference invalidates that role's prior spectrum.
如已确认某角色采用完整的有限差分子空间，可只对该角色填 `"expected_mode_count":"active_dof"`，同时保留选定点的 `structure_sha256`。工具从核对后的 POSCAR 活动分量计数，要求 OUTCAR 明示 IBRION=5 或 6。气相、基底和吸附态可分别给正整数；不会自动扣除平移或转动，也不会根据输出谱反推期望数。查看每个角色的 `mode_count_source` 和 `expected_mode_count`。

某个角色失败时按返回的 `frequency_review_point.role` 和 `frequency_directory` 找原文件；整个参考态或溶液条件出错不归因于最后一份谱。复核 `free_energy.states` 时逐个对照 `parent_point.key`、结构与 POSCAR 摘要、`frequency_poscar_sha256`、`outcar_sha256` 和 `active_dof`。有记录时 `executed_ibrion` 和 `executed_nions` 来自振动 OUTCAR；缺失不等于已验证。选择性冻结要求 IBRION=5，局部位移谱需匹配活动分量，不能用气相模式数代替表面模式数。谐振自由能已含零点能，不要再加一遍。

For a labeled two-face slab, give both `surface_terminations` and the integer `surface_reference_in_plane_matrix` that maps the bulk in-plane cell to the source slab. A nonstoichiometric surface uses the matrix in its reservoir specification. A slab with different faces yields their mean surface energy. Adsorption with extra exchanged species can use `adsorption_reservoirs` with the number of molecular references in the source cell and finite chemical potential bounds for each exchanged species. The frozen and relaxed clean references still describe the same substrate composition. For thermal use, bind the reservoir reference and temperature to the calculation.

To compare reviewed terminations or coverages at fixed charge with an ideal CHE reservoir, use `surface_phase_diagram`. Give the excess free energy in eV for each slab at the baseline voltage, pH and temperature, including its thermal and chemical references. For an already reviewed surface-energy scan, reuse `free_energy.phase_fields` (or the matching temperature row) directly in one phase. It carries temperature, full exposed area and total excess eV after applying the selected `clean_reference`. An asymmetric slab still represents both faces together. Check the reference and any reservoir chemical potentials before supplying phase ID, source, common references, energy model and signed counts. Do not use an adsorption energy per molecule here. Use an identical surface and face convention for every phase. Supply the electron and proton counts for that same exposed area, positive when consumed and negative when released. The result clips coexistence lines to the declared potential/pH domain and to conditions where the phases minimize the supplied energies. Resolve reference or solvent mismatches before retrying. This CHE construction leaves explicit potential-dependent charging, activity, field and solvation responses outside its model.

```json mcp=vasp_task_family_check case=surface_phase_che
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/reviewed-surface-series","task_family":"slab","surface_phase_diagram":{"baseline":{"reference_ref":"reviewed-gas-and-bulk-300K","surface_ref":"Si(001)-one-face","method_ref":"reviewed-PBE-fixed-charge","solvent_ref":"vacuum","temperature_k":300,"potential_v":0,"ph":7,"potential_scale":"SHE"},"potential_scale":"SHE","potential_bounds_v":[-1,1],"ph_bounds":[0,14],"tie_tolerance_ev_per_angstrom2":1e-10,"phases":[{"id":"clean","source_ref":"clean:surface-gibbs","electrons_consumed":0,"protons_consumed":0,"reference_ref":"reviewed-gas-and-bulk-300K","surface_ref":"Si(001)-one-face","method_ref":"reviewed-PBE-fixed-charge","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0},{"id":"reduced","source_ref":"reduced:surface-gibbs","electrons_consumed":1,"protons_consumed":0,"reference_ref":"reviewed-gas-and-bulk-300K","surface_ref":"Si(001)-one-face","method_ref":"reviewed-PBE-fixed-charge","solvent_ref":"vacuum","temperature_k":300,"energy_model":"fixed_charge_che","exposed_area_angstrom2":10,"reference_surface_free_energy_ev":0}],"conditions":[{"potential_v":-0.5,"ph":7},{"potential_v":0.5,"ph":7}]}}}
```

在上例的 `surface_phase_diagram` 内增加 `"potential_series_ph":7`，即可从 `conditions` 中选取 pH 7 的电位序列，读取 `potential_series.csv` 和 `potential_series.document`，后者可直接给 `visualization_scientific_plot` 保存或导出。给出至少两个不同且在界内的电位；按电位排序，重复点取首次，不连不同 pH、不补缺值。图表的电位标度取顶层 `potential_scale`，CSV 另列出基准标度和基准条件。报告中的 `phases` 保留逐相总能、暴露面积、带符号的电子和质子数，可复用它们与同一 `baseline` 重新选条件。`declaration_sha256` 仅绑定本次声明，不是原文件摘要。各相必须使用同一零点；不能把每分子吸附自由能直接作为每个表面晶胞的总自由能。计量未独立配平，最低自由能不代表催化活性。

For a fixed-geometry surface free-energy grid, use the following options in `free_energy` along with the surface convergence arguments and a `states` map bound to the selected point. This example uses the same bulk adjustment at all temperatures. The reservoir maps are illustrative oxygen chemical potentials in eV per atom, aligned with `temperatures_k`. The primary temperature uses the same chemical potentials as the static scan. The bounds in the static scan define the allowed comparison range at each temperature.

```json mcp=vasp_task_family_check case=surface_temperature
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/surface-series","task_family":"convergence","mode":"acceptance","free_energy":{"temperature_k":300,"temperatures_k":[200,300,400],"reference_ref":"fixture:surface-standard","reference_adjustment_ev_per_bulk_cell":0,"reservoir_ref":"fixture:Si-and-O","reservoir_temperature_k":300,"reservoir_chemical_potentials_ev":[{"O":-1.5},{"O":-2},{"O":-2.5}],"states":{}}}}
```

Read `free_energy.temperature_rows` for the selected and per-reference surface means in eV/Å². `face_resolution="mean_only"` identifies an asymmetric slab whose two face energies remain unresolved. Recover any missing frequency pair in the blocked role and use a temperature-matched chemical potential map. For a complete frozen-layer spectrum, `require_active_mode_count=true` checks the number of free lattice directions in its POSCAR. Choose `minimum_frequency_cm1` to flag soft modes for review.

For adsorption referenced to an ideal gas, supply `gas_reference` with `pressure_bar`, `reference_pressure_bar`, `temperature_k` and the same `reference_ref` as the thermal request. Use this pressure shift or the solution activity shift. The pressure shift adds `k_B T ln(p / p_ref)` to the molecular chemical potential. The supplied standard-state adjustment should contain any independently established gas translation, rotation and phase-transfer terms at the reference pressure, excluding the harmonic correction and pressure shift already evaluated by the tool.

To evaluate a fixed-cell frequency spectrum on a temperature grid, supply the collected directory with the actual expected mode count and review the soft-mode threshold. The example uses one active mode. With an explicit pressure, the review reports vibrational internal energy plus the supplied pressure times the POSCAR cell volume. This fixed-volume term excludes thermal expansion, electronic energy and other contributions to the total enthalpy.

局部振动先核对预期模式数。下例只适用于已核实一个活动分量的算例。零频须查位移、恢复力和声学平移处理，不能直接用于热校正。IBRION=5 的选择标记对应笛卡尔方向，斜晶胞优化时相同标记对应晶格方向，须另核实两者张成的子空间。末扰动能量仅见 `diagnostic_last_cycle_toten_ev`。需要参考能量时回到同结构的静态作业。

```json mcp=vasp_task_family_check case=one_coordinate
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/selected-displacements","mode":"acceptance","task_family":"frequency","expected_frequency_modes":1}}
```

```json mcp=vasp_task_family_check case=harmonic_grid
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/frequency","task_family":"frequency","expected_frequency_modes":1,"harmonic_grid":{"temperatures_k":[200,300,400],"minimum_frequency_cm1":50,"require_active_mode_count":true,"pressure_gpa":1}}}
```

## 晶胞与约束建模

For a slab with vacuum along the third lattice vector, check the live `vasp_kpoints_plan` schema and pass these arguments to `chem_compute_call_tool` to preview an explicit Gamma-centered grid.

```json mcp=vasp_kpoints_plan
{"server":"vasp","tool":"vasp_kpoints_plan","arguments":{"strategy":"gamma","mesh":[3,3,1],"shift":[0,0,0]}}
```

Require `result_status="ok"`, `result.mode="Gamma"`, the requested mesh and zero shift. This example uses dimensionless mesh counts and a fractional grid shift. Establish convergence for the actual cell and observable separately.

For the prepared directory, call `vasp_validate_input_set` with `workdir` and `expected_kpoints`. Copy `mesh` and `shift` from the plan and set `centering` to its `mode`. Compare `input_settings.kpoints` with the plan. On `kpoints_expectation_mismatch`, check the generated KPOINTS and resolve the difference before staging. For an existing run compare OUTCAR before interpreting its results.

The `vasp` domain catalog also exposes local modeling adapters before a
VASP run is prepared. Discover their exact schemas through
`chem_compute_list_tools` with `server="vasp"`.

Available operations include:

- `vasp_modeling_slab_candidates` for slab, termination, and vacuum candidates;
- `vasp_modeling_adsorption_sites` and `vasp_modeling_adsorbate_candidates` for
  adsorption sites, placement, and bounded coverage enumeration. Candidate requests
  can enumerate `azimuth_angles_deg` around an `orientation_anchor_index`; outputs
  retain each angle and site source. On compatible fcc(111) slabs, `fcc` and `hcp`
  hollows are classified from subsurface registry. Unknown site kinds are rejected
  with a diagnostic rather than treated as an empty result;
- `vasp_modeling_supercell` and `vasp_modeling_defect_candidates` for supercell,
  vacancy, and substitution candidates;
- `vasp_modeling_neb_interpolate` and `vasp_modeling_neb_optimize` for initial
  NEB paths and bounded local optimization;
- `vasp_modeling_geometry_preoptimize`, `vasp_modeling_preoptimize_candidates`,
  and `vasp_modeling_rank_candidates` for local candidate screening;
- `vasp_modeling_phonon_displacements`, `vasp_modeling_phonon_analyze`,
  `vasp_modeling_elastic_strains`, `vasp_modeling_elastic_analyze`, and
  `vasp_modeling_defect_formation_energy` for derived modeling inputs and
  supplied-result analysis;
- `vasp_modeling_pyxtal_candidates`, `vasp_modeling_genetic_search`, and
  `vasp_modeling_reevaluation_render` for structure search and VASP input
  rendering handoff.

### 超胞候选直接复用

手里只有原胞 POSCAR 时，先用专属推荐入口给扩胞矩阵，不必展开逐原子坐标。下面以 a、b 周期，沿 a 复制两份，换序为 2a、c、−b 为例：

```json mcp=vasp_recommend_task_settings case=local_supercell
{"server":"vasp","tool":"vasp_recommend_task_settings","arguments":{"workdir":"/path/to/parent","task_family":"relax","periodic_boundary_flags":[true,true,false],"supercell_matrix":[[2,0,0],[0,0,1],[0,-1,0]],"maximum_reciprocal_spacing_inv_angstrom":0.35}}
```

矩阵左乘原胞行晶格。此处 `periodic_boundary_flags` 指原胞，`application_plan.preview_parameters.periodic_boundary_flags` 指超胞（此例为 true、false、true，b 方向只取 Γ）。补新目录 `workdir` 后直接调用 `vasp_input_bundle_compile`。保留 `supercell_source` 内的原文件路径、原文件摘要、原周期方向、矩阵及快照摘要，无须传 POSCAR 文本。推荐时的 `expected_structure_sha256` 可核对原胞文件；返回的预览参数里同名字段核对生成的超胞 POSCAR，不能互换。源文件变更后重新核对。此快捷入口限本地，扩胞后最多 4096 个原子。

原 POSCAR 的部分冻结标记按**直接晶格方向**解释，即使坐标用 Cartesian 写入。仅当新晶格方向能精确张成原自由位移子空间时才转换。对角扩胞保留标记；上例换轴后 `T T F` 变为 `T F T`。对 `a+b, b, c` 这样的剪切，原来只允许沿 a 移动的原子无法用新轴的独立开关表示，工具会指出从 1 开始的母结构行号，请另选矩阵。核对 `recommendation.selective_dynamics.selective_flags_preview` 与各副本映射，勿另传覆盖冻结层的策略。快照只表达整原子冻结，部分标记由原文件重建，使用编译参数里的生成 POSCAR 摘要核对。若准备有限差分振动，仍需检查 `displacement_review` 的笛卡尔分量是否等价。

已经运行 `vasp_modeling_supercell` 时，把原样的 `candidates[0]` 传给本地 `vasp_recommend_task_settings.modeling_candidate`，不再填写 `structure_path`。选 `task_family="relax"`、`"static"` 或 `"phonon"`，指定目标倒空间间距。直接沿用变换后的周期方向；不要再填原胞的轴顺序。若建模时未明确物理边界，先确认快照中的 pbc，不能凭真空距离自动决定。

核对 `modeling_source.snapshot_pbc`、`output_sha256` 和原子映射。按输出 POSCAR 行序，`source_indices` 为各副本的唯一编号，`parent_source_indices` 为原胞中对应的源编号，均从 0 起。整原子冻结随副本保留。把 `application_plan.preview_parameters` 直接交给 `vasp_input_bundle_compile`，另填新目录 `workdir`。预览不是执行许可，也不会推定超胞磁序。

### 从选定的表面候选直接预览输入

以 [Cu(111) 和 CO](../../chem-scientific-modeling/references/workflows.md#cu111-和-co) 为例。用 `vasp_modeling_slab_candidates` 的一个 `candidates[i].structure` 作 `vasp_modeling_adsorbate_candidates` 的 `slab`。先复核终止面、位点、覆盖度、键长和取向。不必先导出 POSCAR 或运行预优化。

若基底明确声明 `pbc=[true,true,false]`，位点只在 a、b 方向折回。即使 c 分数坐标小于 0 或大于 1，也应保留其相对于同一表面的高度。取 a × b 的单位法向，检查锚点到顶层位点的法向投影是否为设定高度，并用面内近邻确认顶位或桥位。斜胞不要只看笛卡尔 z 或单独折回吸附物。

1. 调用本地 `vasp_recommend_task_settings`，给出 `workdir`、`backend="local"`、`task_family="adsorption"`，将选中的**完整** `candidates[i]` 对象赋给 `modeling_candidate`。若选的是裸板生成结果或同一覆盖度清单中的零覆盖对照，则用 `task_family="slab"`。零覆盖项须明确给出零占位数、零覆盖分数、零面密度、空位点清单和全体 `substrate` 角色；核对 `modeling_source.zero_coverage_control=true` 及空的 `adsorbate_indices_1based`。有冲突时重查原清单，不能把有吸附物的结构改标签当裸面。裸面和各覆盖态分别预览，核对基底坐标、冻结行和实际网格；裸面优化的预览并不是已收敛的静态能。不要同时传 `structure_path`、自填分组或依赖结构路径的磁序。工具不会读取同目录的 POSCAR 代替候选。
2. 建模程序可能将三维模拟胞记为全周期。确认 a、b 是物理周期方向且沿 c 跨越真空后，传 `periodic_boundary_flags=[true,true,false]`，并按目标精度给出 `maximum_reciprocal_spacing_inv_angstrom`。核对 `modeling_source.snapshot_pbc`、`output_sha256`（结构快照）与从 1 开始的基底、吸附物行号。角色自定义或法向不符时先核对原子映射或使用显式文件。
3. 将 `application_plan.preview_parameters` 整体传给 `vasp_input_bundle_compile`，补上项目根 `project_root` 和全新目录 `workdir`。确认 `structure_identity.source_sha256` 等于推荐的 `structure_sha256`（内联 POSCAR 字节，不是快照摘要）。保持元素块顺序，逐块核对赝势。如果需要新约束，`preview_requires_vaspkit_402` 只表示计划，预览 POSCAR 尚未写入新冻结标记。已有冻结组应显示 `preserve_existing`。Cu 示例应有 27 个 Cu、CO 两行，底层固定 9 个 Cu，CO 不固定。
4. 检查网格、偶极设置和 INCAR 逐项依据。只有获准后再物化。沿用 `defer_potcar=true` 时只有部分输入，不能提交。另行核对合法 POTCAR、哈希、完整输入及预检。提供本地势文件时，预览和写入均会在发布前检查计划的元素块顺序。若出现 `potcar_symbol_order_mismatch`，按 POSCAR 的元素块顺序重新组装势文件，不要为匹配势文件而重排原子行。候选摘要只能检查结构内容，不能证明来源或科学资格。
5. 复用已核对的本地势文件时，先关闭 `defer_potcar`，以 `write=false` 预览实际 `potcar_path` 或本地组装结果。把 `potcar_order.potcar_sha256` 原样交给后续编译的 `expected_potcar_sha256`。若已有目录审计的 `electronic_handoff.potcar_candidate`，且已独立核实同源及适用性，可将其 `path` 和 `source_sha256` 分别用作 `potcar_path` 和 `expected_potcar_sha256`，首次预览即核对。即使元素顺序不变，`potcar_identity_changed` 也表示势文件字节与上次不同。先核对来源和版本，再决定恢复或重新预览；不要直接替换摘要。

### 从原生吸附候选清单准备优化

若已有 `structure_build_adsorption_sites` 的文件，先用同批清单完成结构预检，再将所选 `candidates[i].path` 与 `manifest_path` 一起交给推荐工具。两条路径均可相对于原 `workdir`。确认表面沿 a、b 周期；不要另填分组、索引基或固定层数。

```json mcp=vasp_recommend_task_settings case=adsorption_manifest
{"server":"vasp","tool":"vasp_recommend_task_settings","arguments":{"backend":"local","workdir":"/project","task_family":"adsorption","structure_path":"poses/POSCAR.ads_00_top","candidate_manifest_path":"poses/adsorption_candidates.json","periodic_boundary_flags":[true,true,false]}}
```

只认摘要唯一匹配的原 POSCAR，不用于弛豫后的 CONTCAR。核对 `modeling_source.atom_identity_map_sha256` 与候选一致，并检查从 1 开始的 `adsorbate_indices_1based` 和 `slab_indices_1based`；同元素会合并到同一块，吸附物不一定在末尾。保留已有部分轴冻结或全部可动状态；需要固定底层时在建模时指定 `freeze_policy`。按上文第 3–5 步将预览参数传给编译器，保留 `poscar_path` 和 `expected_structure_sha256`，将输出目录设为新目录。

同批顶位、桥位、空心位可省去逐个传路径。将清单及原 POSCAR 放在同一目录，设置 `candidate_batch`，不要再给单文件路径、摘要、磁序或分组。下面的 2.0 Å 仅是合成单原子演示的最近接触下限，不是通用吸附标准。

```json mcp=vasp_recommend_task_settings case=adsorption_batch
{"server":"vasp","tool":"vasp_recommend_task_settings","arguments":{"backend":"local","workdir":"/project","task_family":"adsorption","candidate_manifest_path":"poses/adsorption_candidates.json","periodic_boundary_flags":[true,true,false],"candidate_batch":{"min_adsorbate_slab_distance":2.0,"adsorbate_source_bond_pairs":[]}}}
```

`adsorbate_source_bond_pairs` 按原吸附物文件的零基顺序输入，单原子用空数组；有原始成键信息时可省略。按 `results` 的清单顺序复核接触距离、真空和冻结层，`invalid`、`review` 不产生编译参数。来自不同母结构或吸附物帧的候选不能当作一组位点对照。复核每项 `recommendation` 的网格和 INCAR 建议，只有预览参数中明确转交的覆盖项才会实际覆盖模板。结构优化步数默认由任务模板提供；显式选 `method_profile="relax"` 时，若推荐 `NSW` 与任务模板不同，预览会带上该值。需另选步数时，仅更新预览的 `incar_overrides.NSW` 并补充依据，保留其他覆盖项，写后检查 INCAR 生效值。逐项处理时，只把 `preview` 项的 `application_plan.preview_parameters` 交给编译器，每项使用独立的新目录。该筛选只检查初态几何和映射，不预测弛豫能、稳定性或活性。

若初态已用 `structure_adsorption_batch_preflight` 检查接触，请将原 `adsorption.ranges` 原样传到 `candidate_batch.adsorption.ranges`（元素名按字母序，如 `Cu-O`）。这些范围是距离除以共价半径之和，不是 Å。`min_adsorbate_slab_distance` 只限制最近距离下限，不能检查是否离得太远。省略范围不会自动继承上次的判据。若同时声明必须保留的 `adsorbate_source_bond_pairs`，范围无法确认这些键时只给诊断；`unconfirmed_bond_pairs` 用零基 POSCAR 行号，不是原分子的行号。`symprec_A` 可随同传递，但不据此筛除对称构型。逐行接触对、片段和末态判据不能直接套在整批初态上；按同一 `candidate_manifest_sha256` 及 `manifest_index` 将预览项与先前 `ok` 项取交集，待核者保留诊断，不加入本轮。交集为空就停下复核，勿回退为全选。

### 同一批初态共用参数和依据

1. 从上一步取 `batch_preview_parameters`（通用入口在 `recommendation_result` 下）。若只优化部分位点，缩减 `adsorption_batch.manifest_indices`，使用原清单零基下标，不按通过筛选后的顺序重编号。被筛掉、换帧或失效的项不能直接加回。
2. 把整份参数传给 `vasp_input_bundle_compile`，补 `project_root` 和项目内尚不存在的绝对 `workdir`，父目录应已存在。保留 `write=false`。默认 `defer_potcar=true` 只能生成部分输入。若有本地合法且已核实的同序势文件，改为 `defer_potcar=false` 并给一个 `potcar_path`。不要在清单或对话中粘贴势文件正文。
3. 一次复核 `common` 中的 INCAR、KPOINTS，各项不同的内容看 `results`。各位点共用一份 `incar_overrides` 和中文 `parameter_reasons`；按 `missing_incar_parameter_reasons` 补齐后重新预览。若位点需要不同磁序或不同设置，改用单项方案。确认全部文件摘要和所选几何，再由用户明确批准本地写入。
4. 保持最终预览的参数，传 `expected_batch_sha256=batch_sha256` 和 `write=true`。摘要绑定选择和拟写文件，不是授权凭证。编译器在临时目录逐项写入、回读，通过后一起发布到 `workdir/inputs/<results[i].directory>`。核实 `input_check`；`partial` 不具备提交条件，`compiled` 也只表示本地输入生成和检查完成。不得据此提交作业。已有目的目录不会覆盖。

For elasticity, `strain_matrices` changes meaning between generation and fitting.
Check the [matrix conventions](scientific-operations.md#elastic-matrix-conventions)
before passing a cell or stress tensor downstream.

These operations return engineering-validation candidates or analysis receipts.
They do not submit VASP jobs and do not establish a scientific result. The
ordinary local modeling adapters do not require persisted research authority.
Inspect current schemas for operation-specific resource and write limits.

## 静态结果对账

静态计算用同一次运行的 OUTCAR 和 OSZICAR。按 [VASP OSZICAR](https://www.vasp.at/wiki/index.php/OSZICAR) 对照 F 与 TOTEN（eV），按 [EDIFF](https://www.vasp.at/wiki/index.php/EDIFF) 检查末步 dE 与 d eps。若出现 `output_alignment_unverified`，检查 `convergence.evidence.blockers`。末行 F 不可读或缺少对应电子步时，不沿用前一轮收敛结论。先分离拼接的运行记录，或重新回收同一作业的完整文件，再复查收敛。保留单个文件的可用观测，不将不同运行的数值组合用于能量比较。

若静态单点诊断发现多个离子步，或 OUTCAR 的执行模式与静态单点不符，检查是否沿用了弛豫日志。结构停止标记不能证明静态电子收敛。恢复同轮电子迭代数据后再检查。

调用 `vasp_task_family_check` 选择 `task_family=static` 和 `mode=acceptance` 时，`static_electronic_convergence_unverified` 表示需要回查 EDIFF、末轮电子迭代和文件对应关系。用 `remote_vasp_monitor_snapshot` 的 `include_convergence_evidence=true` 读取本人指定作业的完整收敛证据，核对 `ionic_settings` 和电子循环数。监控结果仅用于判断进度，仍需按项目回收和复核。

在 `vasp_inspection` 示例中，静态单点的 `ionic.status=not_applicable_static`。有 CONTCAR 时还会按周期边界核对所有坐标。发现 `static_input_geometry_mismatch` 时，核实作业、POSCAR 和 CONTCAR 的归属后重新回收。

```json mcp=vasp_diagnose_convergence case=static_alignment
{"server":"vasp","tool":"vasp_diagnose_convergence","arguments":{"workdir":"/path/to/static","task_type":"static"}}
```

振动验收按完整频谱统计超过容差的虚频，`imaginary_modes_cm1` 只展示前 20 条，实际数量看 `frequency_review.imaginary_mode_count`。示例为 21 个预期模式的极小值检验，按实际振动自由度和研究目的选择预期模式数、允许虚频数及容差。省略 `task_type` 时依据 INCAR 的 IBRION 识别频率计算。核对振型后再用于热力学校正。

查看 `frequency_review.zero_mode_count` 和 `blockers`。精确零频单独列出，不计入虚频容差。即使电子步全部收敛、预期模式齐全，也需要先复核活动自由度与零模的物理来源。频谱达标后仍须分别核查输入和任务执行状态。

```json mcp=vasp_acceptance_check case=full_spectrum
{"server":"vasp","tool":"vasp_acceptance_check","arguments":{"backend":"local","workdir":"/path/to/frequency","expected_frequency_modes":21,"allowed_imaginary_mode_count":0,"imaginary_mode_tolerance_cm1":1,"require_contcar":false}}
```

只回收了 OUTCAR 时可单独指定 `outcar` 调用 `vasp_diagnose_convergence`。批量解析按 `local_outputs` 定位原文件。缓存仅复用相同内容的诊断，不复用临时路径和传输回执。若 `diagnostic_summary.contcar_status` 为 `unparsed`，核实 CONTCAR 的晶胞、坐标、元素分组与计数后再传递结构。可独立查看已读取的电子能量与收敛证据。

```json mcp=chem_compute_project_analyze case=output_alignment
{"project_root":"/path/to/project","engine":"vasp","analysis_kind":"output","local_outputs":{"probe":"/path/to/project/run"},"execute":true}
```

同一快照有 OUTCAR 和 vasprun.xml 时，项目输出分析直接核对最后闭合的计算步。单项看 `analysis_result.diagnostic_summary.frame_alignment`，批量看 `metrics.diagnostic_summary.frame_alignment`。用 `chem_compute_project_tasks(view="full")` 打开 `task.operation_results.analyze.analysis_result.xml_observation` 查看元素、晶胞、坐标、原始力和核对依据。`matched` 只表示该步对齐；缺 CONTCAR 或 OSZICAR 不妨碍查看，不代表通过验收。`unverified` 或 `incomplete` 时分开看 OUTCAR 轨迹与 XML 的 `xml_last_complete_step`，不要将两者合成末态。回执反映读取当时的文件，文件改变后重调分析。

多构型复盘使用 `trajectory_checks`，每个键对应 `local_outputs` 中的一个任务，不能和全批统一的分组或距离判据混用。原子序号从 1 开始，须按本任务的 POSCAR 顺序核实。距离区间（Å）由具体模型确定，以下数字仅演示参数格式。仅在晶胞有效时按周期最短距离统计越界、返回和持续帧数。未指定区间时不推断断键。

```json mcp=chem_compute_project_analyze case=trajectory_review
{"project_root":"/path/to/project","engine":"vasp","backend":"local","task_family":"relax","local_outputs":{"first":"run-a","second":"run-b"},"trajectory_checks":{"first":{"adsorbate_indices_1based":[1,2],"bonds":[{"i_1based":1,"j_1based":2,"min_ang":0.6,"max_ang":1.5}]}},"execute":true}
```

批量先看 `metrics.diagnostic_summary`。从任务详情读取相应分析的 `trajectory_health.segments`，按段查看 `frames`、`bond_history` 和 `scf_history`。最近 5、10、20 个完整帧列出实际样本数，缺步、重启和未知状态不能证明连续失败。后台 `recent_scf` 按电子循环计，另列未确认末步。连续失败先复核电子参数、初始磁性及结构变化，不自动停算。投影磁矩 x 分量变号和距离越界都只提示复核，须结合末态、活动力和收敛判断。静态接频率时沿用已保存的检查条件，局部更新仅覆盖同名字段，有限差分位移必须有限且为正。

## 电子结构与谱线来源

### 从已有目录接续

在本地回收目录调用 `vasp_task_readiness_audit`，阶段用 `postprocess` 或 `acceptance`。以下两次预览读取同一弛豫目录。按模型替换周期轴和收敛要求。

```json mcp=vasp_task_readiness_audit case=local_electronic_sources
{"server":"vasp","tool":"vasp_task_readiness_audit","arguments":{"backend":"local","workdir":"/path/to/project/03_计算/relax","task_family":"relax","stage":"postprocess"}}
```

```json mcp=vasp_recommend_task_settings case=relax_to_scf
{"server":"vasp","tool":"vasp_recommend_task_settings","arguments":{"backend":"local","workdir":"/path/to/project/03_计算/relax","task_family":"static","structure_path":"CONTCAR","periodic_boundary_flags":[false,true,true],"maximum_reciprocal_spacing_inv_angstrom":0.5}}
```

1. 复核原任务记录与告警。`electronic_handoff` 只复用本地清单中的摘要，`same_run_verified=false`。同目录不足以证明 XML、结构、势文件和电荷密度同源。远端快照、链接、空件或超出解析上限的文件不能替代本地原件。
2. 用 `electronic_handoff.xml_sample` 作下例的样本，`sample.next` 用核准的 `application_plan.electronic_next`。补上新 `next.directory` 和已确认同源的 `next.potcar`（可选用 `potcar_candidate`）。工作目录设为共同项目根。此入口沿用 XML 的电子设置，另有磁初态、偶极或冻结策略需要决策时请改用显式编译并复核。这里只传本机势文件引用，不传原文。若生成自洽 DOS，第二次请求改成 `task_family=dos` 并选择对应静态结构，复核 `nedos` 和采样间距。
3. `next.structure` 绑定选择的结构及摘要。检查它和 XML 求值帧的晶胞、元素顺序、坐标及已声明的冻结约束。摘要变更或几何不符时先核对来源。仅逐字节继承的 CONTCAR 会写入 `scientific_spec.vasp_parent_geometry`。去除速度块后请比较 `structure_identity` 的源和计划摘要，不可声称两份文件相同。
4. 静态回收后以 `task_family=static` 再做目录检查。可以直接把 `electronic_handoff.xml_readback` 交给 `chem_compute_call_tool` 做单文件只读解析。核对同源后，`native_pair_arguments_after_review` 可作 `vasp_parse_dos_band` 参数；`charge_candidate` 可作为固定密度能带的 `next.charge` 候选。`electronic_prepare_followup` 的 `next.target=dos` 是自洽 DOS，不能靠附带 CHGCAR 把它改为固定密度。

**接续普通固定密度能带**：已核准的路径只需提供一次。将下例的周期方向和倒格矢端点换成实际值。用返回的 `application_plan.electronic_next` 作 `sample.next`，其中已有选定的结构摘要与原生 `kpath`。核实静态母任务后补上 `next.charge`、`next.potcar` 和 `next.directory`，按下文预览。路径通过坐标检查不代表高对称标签正确或采样已收敛；不提供路径时不猜。若只要编译模板，给 `preview_parameters` 指定新目录即可，模板不代表已沿用母计算的电子设置。

```json mcp=vasp_recommend_task_settings case=scf_to_bands
{"server":"vasp","tool":"vasp_recommend_task_settings","arguments":{"backend":"local","workdir":"/path/to/project/03_计算/scf","task_family":"band","structure_path":"POSCAR","periodic_boundary_flags":[false,true,true],"line_path":["G 0 0 0","Y 0 0.5 0","Y 0 0.5 0","M 0 0.5 0.5"],"points_per_segment":20}}
```

**接续固定密度 DOS**：同一个本地静态目录以 `task_family=static` 做上述检查。只有静态自洽输入记录、XML、非空母电荷、结构及势文件引用齐备且 `charge_geometry.status=matched` 时，才会给出 `electronic_handoff.fixed_density_dos_after_review`。通用静态模板若未显式写 ICHARG，检查 `charge_execution`：只用同目录 XML 头部明确给出的 `parameters.NSW=0` 和自洽 ICHARG（0、1、2）补证，不推定默认值。参数段在前 2 MB 内不可核实则为 `unverified`；发现 INCAR 或 XML 中明确冲突则为 `conflict`，不提供该交接。它不证明这些文件同源或收敛。核对原始回执、收敛、电子设置、势文件和许可后，才使用以下三个片段：

1. 给 `recommendation_request.arguments` 补上真实 `periodic_boundary_flags` 和拟用的倒空间精度，通过 `chem_compute_call_tool` 取 `application_plan.preview_parameters`。
2. 合并 `compile_source_parameters`，把 `workdir` 设为项目内新的输入目录，调用 `vasp_input_bundle_compile`。这是模板，须复核母任务 ENCUT、自旋、U 和其他方法设置，保留 `ICHARG=11`、`LCHARG=.FALSE.`，补齐逐项中文依据再写。不要手动把 CHGCAR 塞进这一目录。
3. 给 `project_prepare` 补上 `project_root`、新 `task_id` 和上一步的 `source_directory`，用 `chem_compute_project_prepare` 预览。保留母文件的 `input_paths` 和 `scientific_spec`。摘要或几何变化须重新核对来源。确认后才在独立任务目录执行本地准备，复核 `input_identity.CHGCAR.sha256`，不自动提交。没有同源证据时不要绑定。需要跨目录引用自洽 XML 时保留其摘要，并用共同项目根做路径检查。

**沿用明确选择的规则网格**：对静态 SCF 或自洽 DOS，将核过的 `vasp_validate_input_set.input_settings.kpoints` 三项一起合入 `sample.next`，例如 `"mesh":[4,6,1],"centering":"Monkhorst","shift":[0.5,0,0]`。保留 `structure` 摘要和物理周期方向；真空轴取一个点且偏移为零。`shift` 是 KPOINTS 第五行的显式偏移，不含偶数 Monkhorst-Pack 网格自身偏移。仅给 mesh 时仍默认 Gamma、零偏移。若按目标间距推荐，使用推荐所得 mesh；此入口写明确 KPOINTS，不把母任务 INCAR 的 KSPACING 当重复生效的设置。检查 `preview.kpoints`、`preparation.kpoints_verified`，写后用 `expected_kpoints` 回读网格。能带线模式只给 `kpath`，不要混传规则网格。

先用 `electronic_prepare_followup` 预览。母任务是已收敛的弛豫时，选 `next.target=scf`，给定已核对的 `mesh`、`potcar` 和新目录。核对最终几何、元素顺序、约束、磁矩和 U 参数。只有初始结构记载选择性约束时按相同原子顺序继承，位置仍取末态。从建模记录传入 `next.periodic_boundary_flags`，分子、链、单层的非周期方向网格取 1。拿到自洽输出后，可选 `target=dos`（重新自洽，给定 `mesh` 和 `nedos`）或 `target=bands`（下例固定密度）。将 `vasp_kpoints_plan` 的 `content` 原样传入 `kpath`。替换下例路径与 SHA-256，核实 XML 和 CHGCAR 来自同一自洽任务。几何和电子数相符并不能证明同源。

```json mcp=electronic_prepare_followup case=band_from_scf
{"server":"electronic-post","tool":"electronic_prepare_followup","arguments":{"workdir":"/path/to/project","execute":false,"analysis_batch":{"samples":[{"id":"bands","path":"scf/vasprun.xml","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000","next":{"target":"bands","periodic_boundary_flags":[true,true,false],"directory":"03_计算/bands","kpath":"line\n10\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n","potcar":{"id":"parent-potentials","path":"scf/POTCAR","source_sha256":"1111111111111111111111111111111111111111111111111111111111111111"},"charge":{"path":"scf/CHGCAR","source_sha256":"2222222222222222222222222222222222222222222222222222222222222222"}}}]}}}
```

复核后 `execute=true` 只写本地输入。项目预览需要在项目目录之外配置 `CHEM_COMPUTE_EVIDENCE_ROOT`。确认 `preparation.blockers` 和 `project_prepare_blockers` 为空，给 `preparation.project_prepare` 补上 `project_root` 和新 `task_id` 调 `chem_compute_project_prepare` 预览。不要删除 `source_directory`、能带的 `input_paths` 或 `scientific_spec.vasp_parent_artifacts`。核对 `prepared_task_family` 及 `parent_artifact_inputs.CHGCAR.sha256`。计划状态不等于允许提交。

回收 ICHARG=11 能带后，用 `scf` 指定生成 CHGCAR 的自洽 XML，用 `kpath` 指定实际计算路径。本地或已回收的目录可用 `vasp_task_readiness_audit`（`task_family=band`、`stage=postprocess`）传入明确的 `periodic_boundary_flags`；未给则不验证周期方向。复核 KPOINTS 摘要和运行来源后，可用 `electronic_handoff.xml_sample` 作样本，将 `kpath_candidate.kpath` 作为可选路径，`scf` 取对应静态目录的 `xml_sample`。已明确的路径优先，不自动拼接；核对 `kpath_issues`。路径候选仅归一化倒格矢线段，不验证高对称标签，也不改变默认 XML 解析。下例仅示意每段 2 点的核对。替换两份源文件和摘要。查看 `path_verified`、`fermi_ev`、`reference` 及每条记录的错误，采样带隙不代表全布里渊区带隙。没有匹配自洽参照时不采用路径自身的费米能判带隙。外场、固定自旋差或 +U 的电荷展开设置不一致时先恢复对应的母任务。按 [VASP ICHARG](https://vasp.at/wiki/ICHARG)，ICHARG=12 采用原子电荷叠加，不能声称使用了自洽母任务的密度。

```json mcp=sumo_band_dos_render case=scf_fermi
{"server":"electronic-post","tool":"sumo_band_dos_render","arguments":{"workdir":"/path/to/project","parse_only":true,"analysis_batch":{"detail":true,"samples":[{"id":"bands","path":"bands/vasprun.xml","source_sha256":"0000000000000000000000000000000000000000000000000000000000000000","kpath":"line\n2\nLine-mode\nReciprocal\n0 0 0 ! G\n0.5 0 0 ! X\n","scf":{"id":"static","path":"scf/vasprun.xml","source_sha256":"1111111111111111111111111111111111111111111111111111111111111111"}}]}}}
```

若 `analysis_batch` 的能带记录为 `crossing_occupation_conflict`，先查各通道的 `occupation_review`。同一静态自洽 XML 在正权重网格、普通高斯或费米展宽下，穿越费米能的能带若在上方明确满占或下方明确全空，保留采样穿越和首个冲突点，不据此判金属或半金属。用 `detail=true` 核对原始占据、k 点和能带序号。标量 XML 需按权重与 NELECT 核实每自旋填充，不套用 EIGENVAL 的占据上限。若使用外部自洽参考、固定占据、自旋数约束或含零权重点，`not_checked` 仅说明未用本判据核对，不保证采样分类成立。

使用外场或偶极修正时，还要对照母计算和能带的 `EFIELD`、`LDIPOL`、`IDIPOL`、`DIPOL`，包括仅记录在 XML 的 INCAR 段中的值。场强相同而方向不同也不能共用母计算的费米能量。若是有意改变电场，分开读取各自 DOS，查看 `compatibility.mismatches`；各自 `E-E_F` 的变化不能直接解释为相对于共同真空的能级移动。

物化后在实际输入目录做预检。常规固定母密度能带用 `band`，检查线模式、ICHARG=11 和非空 CHGCAR，不要求 NEDOS。态密度改用 `dos`，核对规则网格和 NEDOS。显式 NSW=0、ICHARG=2 的自洽 DOS 不要求母密度。读取母密度时不要覆盖 CHGCAR，复核 `LCHARG=.FALSE.` 和来源摘要。本地固定密度（ICHARG=11）预检另查 `details.fixed_density_geometry`。它比较 CHGCAR 结构头与 POSCAR 的晶胞、逐行元素和坐标，允许周期等价位置，不把同种原子互换当作相同顺序。若不符，重新选择对应静态密度，不要单独重排 POSCAR。无法解析或远端仅有文件元数据时为 `unverified`，须另核对。即使 `matched` 也只代表几何相符，不验证密度网格内容、自旋通道、方法、来源或自洽收敛。ICHARG=1 只用作初始密度，不沿用这一固定几何判据。

进一步用 `chem_compute_project_prepare` 为 `task_family=dos` 或 `band` 准备 ICHARG=11 固定密度任务时，原输入包及 `input_paths` 中母 CHGCAR 的字节会按 `scientific_spec.vasp_parent_artifacts.CHGCAR` 复核。必须显式 `LCHARG=.FALSE.`。即使哈希相符也会检查网格数值是否完整、有限，以及标量、共线双通道或非共线四分量是否相符。遇到 `vasp_chgcar_spin_grid_count_mismatch` 时核实母任务的自旋设置并取回原文件，不要为了通过检查擅改 ISPIN。该检查不证明母计算已收敛或方法一致。

```json mcp=vasp_task_family_check case=band_preflight
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/bands","task_family":"band","mode":"preflight"}}
```

上述模板不是全部能带路线。已有 [混合泛函能带](https://vasp.at/wiki/Band-structure_calculation_using_hybrid_functionals) 保留自洽积分点及零权重路径，或按实际版本核对 `KPOINTS_OPT`，不要改成 ICHARG=11 的单独线模式。使用相应 `hybrid` 或 `hse` 入口复核方法。`advanced_band_path_requires_review` 只表明预检发现候选点，仍要核对网格完整性、权重、路径和额外文件是否实际带入任务。非自洽 ICHARG=10 需要相符的 WAVECAR，ICHARG=12 为原子密度叠加，均不能声称读取了自洽 CHGCAR。这些路线不由 `electronic_prepare_followup` 的固定密度模板生成。

对回收的非自洽 DOS 任务，先核对输入、显式 NEDOS 与 DOSCAR 声明值和两份原生表的完整性。若只保留了 XML，`xml_spectral_rows` 统计最后一个计算步骤中数值可读的本征值与总 DOS 记录。空表、坏数值或截断时，恢复同一次计算的文件。即使存在数值行，也需要用相应的 DOS 或能带解析核实网格、占据和归一化。下例只适用于非自洽 DOS 方案，自洽静态单点使用下文的静态验收。

```json mcp=vasp_dos_band_check case=collected_dos
{"server":"vasp","tool":"vasp_dos_band_check","arguments":{"workdir":"/path/to/collected-dos"}}
```

已有本地回收目录时，`chem_compute_project_analyze` 选 `analysis_kind="dos"`、`dos_projection="element_spd"`、`dos_elements=["Fe"]` 可读取 XML 的元素投影。核对 `analysis_result.plot_data` 的来源摘要、`fermi_energy_ev` 和图例；`↑`、`↓` 是原始共线通道，未对负向显示取反。两套计算逐位点对照时，给 `sumo_band_dos_render.dos_batch` 的选择指定 `mapped=true`、元素及轨道，并在每个样本的 `site_atoms` 中按各自结构填写一基行号。不能直接沿用另一任务的行号。每套曲线的 `E-E_F` 都相对各自费米能量，不是共同真空零点。

若出现 `projection_ion_order_mismatch` 或 `invalid_projection_spin`，请核对同次归档 XML 的离子编号和自旋标记，不要据此汇总受影响的投影。仍可单独请求 `dos_projection="total"` 复查合法的总 DOS。非共线磁化分量不能当共线上下自旋通道。

对 VASPKIT 分自旋投影态密度，两个通道需要来自同次计算的独立文件，并使用相同能量网格。先核对轨道表头和能量零点。导出 DAT 保留原始符号。若通道或请求的导出不可用，总状态为 `partial`，请检查 `projected_dos` 和 `plot_artifact` 后恢复缺失部分。

```json mcp=vasp_parse_dos_band case=signed_pdos
{"server":"vasp","tool":"vasp_parse_dos_band","arguments":{"workdir":"/path/to/projected","projected_dos":{"file":"UP.dat","spin_down_file":"DN.dat","orbitals":["s","p"],"output_dat":"summed.dat"}}}
```

电荷后处理会标记空文件、目录及符号链接。固定电荷序列的 OUTCAR 和差分电荷的各份网格分别需要独立文件，硬链接别名仍代表同一份数据。需要 ELF 时显式检查网格。读取失败时先回收同一作业的完整 ELFCAR，CHGCAR 不能替代它。这里只核对文件和网格，未判定成键。

```json mcp=vasp_charge_post_check case=collected_elf
{"server":"vasp","tool":"vasp_charge_post_check","arguments":{"workdir":"/path/to/collected-charge","inspect_elf":true}}
```

检查 [IBRION](https://www.vasp.at/wiki/index.php/IBRION) 和 [NSW](https://www.vasp.at/wiki/index.php/NSW)。单点静态任务通常用 `IBRION=-1`、`NSW=0`。使用上文 `ionic_frames` 对照同轮输出时，`ionic_stop_review.criterion=not_applicable_static` 表示只检查电子收敛，力用于诊断。正负或零 EDIFFG 都不要求静态任务出现离子停止标记。所有原子应保持输入位置，包括可动原子，整晶格平移视为等价。

用 `chem_compute_project_vasp_assess` 的 `stage=static` 复核静态输入与实际执行的参数、晶胞和坐标。检查 `geometry.static_outcar_max_position_delta_ang`，为空说明缺乏可比的 OUTCAR 坐标。若执行设置、原子顺序、坐标或 XML 步数不符，先从原作业恢复匹配的输入和输出。仅凭两次能量接近无法确认任务身份。

自动 Γ 或 Monkhorst-Pack 网格可在 `summary.static_kpoints` 查看 OUTCAR 的网格、偏移与已核对的倒空间点数。不可判定或缺少字段时需单独检查采样。该检查不涵盖不可约点权重或 k 点收敛性。

将 OSZICAR 随静态作业回收。项目验收会核对回收记录中的 OSZICAR，返回 `electronic.oszicar_sha256`，检查电子步、末步 F 和显式正 EDIFF 对应的两项能量变化。未回收时不读取同目录其它 OSZICAR。若 XML 中有电子步、ISMEAR、SIGMA，也应与 OUTCAR 步数及相应的显式输入一致。文件截断或步数冲突时，先核查同一作业完整文件。

弛豫需要 CONTCAR。静态和频率任务按原 POSCAR 核对，勿拿频率位移后的末帧替换母结构。可选 XML 截断且文件稳定时，独立核对 OUTCAR 并保留告警。方法要求 XML 或读取时文件发生变化时，须先找回同任务的稳定完整文件。

局部有限位移验收使用 IBRION=5、NFREE=2 或 4，核对 OUTCAR 的原始晶胞、分数坐标和实际参数。`geometry.frequency_reference_verified` 为假时检查缺项告警或错配原因。动力学、多图像及二聚体任务不能按普通弛豫自动推断。另给冻结母结构时，输入 POSCAR 自身的约束仍有效。氢归属变化时，`hydrogen_assignments` 中的 `owner_1based` 和 `distance_ang` 表示实际最近邻及距离，原指定对象及距离见 `expected_owner_1based`、`expected_distance_ang`。

已绑定的 KPOINTS 即使未随输出回收，也须与原任务记录一致。静态 Si 两原子验证可用以下方法版本，仅适用于 ENCUT=350 eV、IBRION=-1、NSW=0 且保留完整 vasprun.xml 的工程验证。其它体系应选择相应的研究方法。

```json mcp=chem_compute_project_vasp_assess case=si_static_readback
{"project_root":"/path/to/project","task_id":"si-static","stage":"static","execute":true,"scientific_spec":{"method_profile":"method.vasp.si-static-validation","method_version":"1"}}
```

远端 `vasp_acceptance_check` 的快照可能缺少方法说明。若出现 `runbook_missing_method_profile`，先核对任务身份和远端输入哈希，再将同一任务准备时生成的本地 `runbook.md` 绝对路径传给 `runbook`。这里的 `method_profile: static` 描述任务族，不能代替上面项目验收使用的版本化方法。原始方法记录缺失时保留阻塞。

```json mcp=vasp_acceptance_check case=collected_static_acceptance
{"server":"vasp","tool":"vasp_acceptance_check","arguments":{"backend":"remote","target":"cluster-alias","remote_root":"/authorized/root","workdir":"/authorized/root/calculations/si-static","task_type":"static","runbook":"/path/to/prepared-static/runbook.md"}}
```

本地用 `vasp_acceptance_by_family` 复核同一静态任务。下例只展示路径，须从上游记录传入 `structure_package_ref`、`input_bundle_ref`、`method_profile_ref`、`reference_state_ref`、`convergence_gate_ref`、`convergence_gate_status`、`evidence_packet_ref` 和对应的 `structure_package_summary`、`input_bundle_summary`。原样传递收敛状态，缺少记录时保留拒绝结果。

```json mcp=vasp_acceptance_by_family case=static_handoff
{"server":"vasp","tool":"vasp_acceptance_by_family","arguments":{"workdir":"/path/to/collected-static","task_family":"static","runbook":"/path/to/prepared-static/runbook.md"}}
```

遇到 `static_parser_result_incomplete`，检查 `parser_result.blockers`、`profile_summary` 和 `failure_class`，从同一任务补齐方法记录或重新回收缺失产物。专用解析器须返回 `ok`，通用验收器须返回 `accepted`。引用错配时核实原始结构、输入与任务身份。引用检查不会解析引用指向的证据，即使通过也不能直接确认科学结论。

静态能量验收时，若 XML 给出了末步 `e_fr_energy`，需与 OUTCAR 的 `free energy TOTEN` 一致（沿用弛豫的绝对容差 10⁻⁵ eV）。`static_final_vasprun_energy_mismatch` 提示先核对同一轮输出及文件哈希。σ→0 外推能量单独核对，不能替代自由能。

When no spin channel contains both an occupied and an empty state, `band_gap` is null even if the cross-channel `fundamental_band_gap` can be read. Check occupations and the available band range before using either value.

For a collected static run, take both digests from the same `vasp_collection.artifacts` receipt. Check each local SHA-256 against the remote digest before replacing both placeholders. This mode verifies the requested bytes for DOSCAR and EIGENVAL only, up to 128 MB each. It skips other files and excludes `projected_dos`. On a mismatch, verify the task and recollect its outputs. A matching hash alone cannot establish a common task or a converged spectrum.

```json mcp=vasp_parse_dos_band case=collected_static_spectrum
{"server":"vasp","tool":"vasp_parse_dos_band","arguments":{"workdir":"/path/to/collected-static","source_sha256":{"DOSCAR":"0000000000000000000000000000000000000000000000000000000000000000","EIGENVAL":"1111111111111111111111111111111111111111111111111111111111111111"},"occupancy_cutoff":0.5}}
```

For an exploratory summary of available files without a collection receipt, omit both digests. An empty directory returns `unavailable`.

An unreadable PROCAR header leaves the independent DOS and band edges available. Check `procar_summary.status` and `scope`. A `head_and_tail` count describes only sampled projection rows. Use the full projection reader to verify orbital weights and spin channels.

```json mcp=vasp_parse_dos_band case=static_eigenvalues
{"server":"vasp","tool":"vasp_parse_dos_band","arguments":{"workdir":"/path/to/collected-static","occupancy_cutoff":0.5}}
```

## 路径与逐像诊断

检查回收的本地路径时，先逐图读取末步。

```json mcp=vasp_parse_neb case=local_terminal_images
{"server":"vasp","tool":"vasp_parse_neb","arguments":{"backend":"local","workdir":"/path/to/collected-neb"}}
```

本地 OUTCAR 超过 256 KiB 尾窗时，按整条带额外最多 128,000,000 字节流式核对完整日志。单段、正常结尾但未达精度的内图会报告 `internal_image_accuracy_not_reached`，可读同一步的能量和力。截断、拼接、扫描期间有变化或超出预算时，缺失证据保持未知。远端尾窗不能替代本地全日志。发现致命标记先核实作业与输出来源。缺证、异常或未收敛的路径不报告势垒或过渡态。

本地单段全日志扫描另报 `outcar_ionic_step`，即使电子步表头早于尾窗也能核对。`ionic_step` 仍来自 OSZICAR。仅缺 OSZICAR 时，可查看同一步 OUTCAR 的 `neb_optimizer_max_force_ev_per_ang` 和有符号切向投影 `tangent_force_ev_per_ang`，不以原始笛卡尔最大力替代。核对端点 `poscar_force_frame` 和内图 `contcar_force_frame`，如有 `different_positions`，先复核原子排序与结构来源，不将这些能量直接归到当前结构，也不据此确认势垒。

本地原生单段日志有完整端点力表时，查看 `endpoint_geometry_review`：分别把路径 POSCAR 与 OUTCAR 初始分数坐标、末力表坐标按原序作最小镜像比较。先看两帧各自晶胞是否一致；未见晶胞或帧时不能确认。仅周期平移无需据此重算。仅匹配初态时先找该端点弛豫的 CONTCAR。末帧不符时按 `row_review` 提示的行号核对原始输入、约束和相邻图原子身份，最近同元素行不是已确认的映射，勿据此单独重排端点。

逐像进展只在同一作业、同一分配周期、编号连续且唯一的前后快照间比较。电子步推进不代表完成离子步。垂直力与优化器最大力分别核对同一步，缺项不从旧步补。若 OUTCAR 已有更新的离子能量表而 OSZICAR 滞后，等文件同步后重读。切向投影缺失或不一致时保留独立可核对的优化器摘要，暂停逐原子归因和势垒判定。

续算预览核对所有内图的步号。有原生终态 OUTCAR 时，还会将最后力表的坐标与 CONTCAR 作周期最小镜像比较。没有离子日志的独立几何暂存无法证明步号。核对 `checkpoint_step`、端点和各图结构哈希后再决定是否继续。几何重启可用不代表路径达标。

本地回收后检查编号缺口、各像的 `parser_blockers` 和最新完整离子步。缺 INCAR 时仍能检出可见编号间的缺像，但无法证明末端之后没有缺像。OSZICAR 末条损坏或有新电子步时，先补齐该像同一轮日志。保留的旧能量仅供诊断。

遇到 `oszicar_last_ionic_step_invalid` 或 `oszicar_outcar_step_mismatch`，先核对 OSZICAR 同一步的 F、E0 和 OUTCAR 迭代号。`latest_cycle_energy_missing` 时查看力表后的离子步 TOTEN（eV），不能用先前的电子步能量补齐。`neb_optimizer_summary_invalid` 时核对该步投影力摘要是否唯一且完整。仅重新回收受影响图像的对应文件再复核，缺端点能量或路径未收敛时不据此给出势垒。

```json mcp=vasp_neb_check case=collected_images
{"server":"vasp","tool":"vasp_neb_check","arguments":{"backend":"local","workdir":"/path/to/collected-neb"}}
```

项目资格复核使用当前计算任务引用和与之绑定的完整证据。只有通过项目上下文、逐文件哈希、路径与势垒等检查才可能返回 `internal_review_candidate`。若报 `observation_image_sequence_invalid`，核对每张图的数字编号是否唯一、连续、按路径递增。核对 `energy_convention`，勿混用 TOTEN 和 σ→0。缺证时恢复原任务快照，不能把 MLIP 路径或模型能量当成 VASP 端点及中间像。

```json mcp=vasp_neb_qualify_project case=bound_neb
{"server":"vasp","tool":"vasp_neb_qualify_project","arguments":{"project_root":"/path/to/project","task_ref":{"ref_id":"task.vasp.neb","ref_type":"calculation_task"}}}
```

项目资格检查遇到文件缺失或版本不符时，用 `source_issue.expected_file.relative_path` 定位路径根下的首个冲突（例如 `01/OUTCAR`）。按绑定的字节数与摘要找回同一次计算的原文件。大小不符时不读取大文件，故没有 `observed_sha256`；实际读完但内容不符时另列此摘要。不要把不同重算版本拼在同一路径上。

对已登记的远端路径，优先用一次 `vasp_neb_band_diagnostics`，把下例的 `source_dir` 换为 `parent_task_id`。本地回收目录用下例。只读核对连续的 1–32 张中间图像。远端复核登记的 INCAR 和图像 POSCAR 哈希。每图只取最近 8 MiB OUTCAR、1 MiB OSZICAR，按 Iteration、F 与 TOTEN 对齐，避免把下一步的力或切线拼入上一步。缺表、不同步或超出读取范围时检查每图 error 和步号，必要时回收对应文件，避免反复查询相同尾部。

日常查力用项目状态。多条路径将 task_id 换成 task_ids 数组。检查身份匹配后的 job_summary.neb_progress 或 jobs 各行的 neb_progress。仅全部图像步号和能量对齐才使用 common_step、max_optimizer_force_ev_per_ang、peak_images 与 force_ratio。短回执在 row_previews.jobs.rows 里保留 image_forces_ev_per_ang。未对齐时查看逐图步号和缺失证据，不以部分最大力判断达标。

```json mcp=chem_compute_project_status case=neb_optimizer
{"project_root":"/project","engine":"vasp","task_id":"band","include_progress":true}
```

逐原子诊断示例

```json mcp=vasp_neb_band_diagnostics
{"server":"vasp","tool":"vasp_neb_band_diagnostics","arguments":{"project_root":"/project","source_dir":"03_计算/band_01","history_steps":3,"top_atoms":3,"moment_atoms_1based":[1]}}
```

本地 `source_dir` 缺图像目录时先查 `collection_issues_by_image`，按原编号补齐。文件读取失败时检查 `failed_file`、`file_issue` 和 `missing_files`（相对路径）。缺端点 POSCAR 会使回执为 `partial`，不丢弃独立可读的内部像记录；端点不要求 OUTCAR 或 OSZICAR。多余数字目录、远端身份核对和续算检查不放宽。

先看 `structure_review`。核对各像 POSCAR 的元素顺序、选择性冻结和固定晶胞；`conflicting_images` 按像号列出与 `reference_image` 的差异。若有明确冲突，保留单像读数，不跨图像给出峰值或整带力判定。同元素的逐原子映射不能仅凭元素顺序证明。端点未读到时查看 `collection_issues_by_image` 或 `unreadable_images`；独立的内部读数仍可查看。

再看 `image_review`。对最近对齐的单像力表，`electronic_failure_images` 表示末轮电子迭代明确失败，`electronic_unconfirmed_images` 表示无确认记录。前者保留原始能量和力但不排能量峰；后者仍可看采样趋势。检查已结束但无离子停止标志的 `closed_without_ionic_stop`，以及各像最近可读步中力未低于负 EDIFFG 目标的 `at_or_above_force_target`（无力目标时为空值）。`newer_cycle_images` 说明力表后还有更新的迭代迹象，不代表仍在运行。

`internal_energy_profile.relative_energy_ev_by_image` 单位 eV，只比较齐全且同一步的内部像，以其中最低的 OSZICAR F 为零，不是相对于初态的势垒。即使 `electronic_markers_complete` 为真也要另查离子停止和路径资格；最高像不是已确认的过渡态。

图像落后或末步缺力时看 `last_common_sample`；项目 `chem_compute_project_analyze` 的 NEB 分析在 `neb_sampling_review` 中返回相同诊断（最近 3 步窗口）。这是中间像力表行数齐全、有优化器力、F 与 TOTEN 对得上且未报告电子失败的最近共同步，不替换当前步或覆盖解析阻塞。另看 `last_common_sample_with_tangent`：要求各像还打印了切向投影，不证明逐原子投影已核验。对照 `terminal_steps`、`missing_terminal_optimizer_force`、`missing_terminal_tangent_projection` 和 `unverified_atom_projections`。固定原子上的原始力不能替代优化器力；没有共同证据时不要拼接各像末步。

在 `vasp_neb_band_diagnostics` 中，`peak_images` 是优化器力最大的像。查同一步内部能量最高像用 `internal_energy_profile.highest_internal_images`（OSZICAR F，和 OUTCAR TOTEN 核对，单位 eV）。并列时保留全部，不含两端，不能据此给出势垒。核查 `ionic_stop_review` 的力阈值和逐像末步离子停止标志。即使电子 EDIFF 已满足、各像正常结束、优化器力低于目标，仍可能缺离子收敛证据。对未确认的像重新核对完整日志，之后单独走路径资格检查。

出现 `latest_complete_neb_frame_unverified` 时逐图像复查同一步的 TOTEN 与 F、零展宽能与 E0，并核对实际打印的优化器力。能量冲突时不可用该力证明路径收敛。`unverified_atom_projections` 按图像列出无法给出原子排名的原因。`optimizer_mismatch` 表示重建力与打印值不符，仍可查看同步的优化器力。能垒复核要求中间图像的正整数步号一致，独立端点可以来自不同步号。缺图、缺投影力或路径未收敛时保留诊断，不能用最高图像替代合格鞍点。

moment_atoms_1based 选取 1–32 个 POSCAR 序号，省略时每图取绝对局域磁矩最大的 top_atoms 个。images[].local_moments.atoms 的 history_mu_b 按该图 history 步号排列，delta_mu_b 是最新步减前一步，neighbor_delta_mu_b 是当前图像减同一步的前一张中间图像。根级 local_moments 在所有原子中找出相邻两步和同一步相邻图像的最大绝对变化，保留后者减前者的符号。核对 observed_images 和 missing_images，缺测时仅比较有完整数据的相邻对。仅读取共线 OUTCAR magnetization (x) 的 tot 列，缺失或非共线时不以总磁矩代替。按 [VASP LORBIT](https://www.vasp.at/wiki/index.php/LORBIT) 在相同投影设置与原子对应下作定性比较。

仅同一步齐全时报告优化器最大力、峰值图像和负 EDIFFG 的比值。原始力包含固定原子。普通固定晶胞 NEB 用打印的切线与平行分量重建活动方向力，按 1 起始原子序号返回排名，最大值和打印值相差超过 0.00005 eV/Å 时不返回排名。该容差只用于核对打印舍入。攀爬图像、双重投影和变胞不套用普通投影。参见 [VASP NEB](https://www.vasp.at/wiki/index.php/Nudged_elastic_bands) 和 ASE 的 ImprovedTangentMethod.add_image_force。history 中的 mag 是 OSZICAR 标量总磁矩（μB），对比相邻步差和同一步跨图像范围，缺值保留未知。磁矩跳变需复查自旋态，不能据此判定局域翻转、鞍点或势垒。

用 `band_history` 逐步比较中间图像。每一步只有全部图像的步号、能量、优化力和对应的 OUTCAR `LOOP+` 实时秒数可核对时，才给出 `fastest_images`、`slowest_images` 和用时范围。查看 `timing.matched_steps`、`last_step` 及 `slowest_counts`，并列均计入。统计范围仅限所取历史窗口。图像间同步等待也会计入耗时，单次排名不能定位性能瓶颈。`all_logs_closed` 要求每张中间像都能看见同次运行的头尾。缺头、截尾和追加重启时，复核各图 `outcar_run` 和完整文件。日志闭合、数值收敛及势垒资格分别判断。

## 路径续算

若仅修改尚未提交任务的分区或资源，用原任务、目录和 `neb_path` 重新调用 `chem_compute_project_prepare`，说明 `input_revision_reason`。复核当前授权、本地清单、编号结构及远端全部输入摘要。`reused_existing_inputs=true` 和 `files_written=false` 表示沿用原输入。提交时绑定新计划的 `expected_input_identity`，无需重传路径。提交状态不明时先对账。已运行的路径按下文建立独立续算任务。

当 `chem_compute_project_analyze` 返回 `partial`、`output_parsed=true` 和 `output_parse_scope=internal_images` 时，在 `source_dir` 查看已核实的文件。`neb_readout` 给出共同步号、中间像数、缺独立输出的端点和未收敛的中间像。保留两端独立任务的结果，核对端点和路径收敛后再评估势垒。远端快照失败或截断时重新读取，缺图、混步或身份不符时先核对原任务。

项目 NEB 回执带有 `paths_relative_to_verified_snapshot` 时，`.` 代表解析快照根，图像和文件路径相对于该根。用 `output_identity` 核对 `source_dir` 下的实际文件。仅列在 `analysis_input_identity` 的 POSCAR 来自已核实的准备记录，不能据此推断端点输出已回收。

修改精度后从完整路径重新准备时，核对父任务终态和各图像最近一步，使用新任务与新目录。远端仍将 source_dir 换为 parent_task_id。expected_step 绑定各 OSZICAR 最后完整步，CONTCAR 本身没有步号。用两端 POSCAR 和全部中间 CONTCAR，保持原子顺序、晶胞和整原子固定约束，不插值。缺图、混步、部分方向约束或文件变化时停止，先检查来源。inherit_settings=true 继承父 INCAR 和规则网格，按明确覆盖项重新编译，须为干净电子起点。默认 false 用新输入配方，适用于另选网格。复核物理方法、并行参数、POTCAR 和端点参照，勿混用不同精度的能量。下列数值仅作示例。预览后按授权执行 prepare，再以同一子任务提交，不复用父作业号。

指定远端目录做续算预览时，未提供 POTCAR 来源会自动延后处理。若要复用已有完整赝势，在下例的 input_bundle_arguments 中加入 `"potcar_path":"/project/03_计算/band_01/POTCAR"`，使用本机实际路径，省略 defer_potcar。预览按拟用 POSCAR 核对元素顺序、数据集结束标记及指定的 potential_family、potential_mapping。核对 prepare_stages.local_potcar_identity 的 sha256 和 bytes 是否与父任务 input_identity.POTCAR 一致。文件缺失或不匹配时检查路径和赝势版本，不要改用延后处理绕过错误。预览不会写入文件或授权提交，实际执行仍需完整输入检查。

```json mcp=chem_compute_project_prepare case=neb_restart
{"project_root":"/project","task_id":"band-refined","engine":"vasp","backend":"remote","target":"example","remote_root":"/scratch/project","remote_workdir":"/scratch/project/calculations/band_refined_01","task_family":"neb","execute":false,"neb_restart":{"source_dir":"03_计算/band_01","expected_step":2,"inherit_settings":true},"input_bundle_arguments":{"prefer_vaspkit":false,"incar_overrides":{"ENCUT":480,"EDIFF":1e-6,"EDIFFG":-0.02},"parameter_reasons":{"ENCUT":"提高截断能以检查路径能量对基组的敏感性。","EDIFF":"收紧电子收敛以减小力的数值噪声。","EDIFFG":"以更严格的优化力阈值复查路径。"}}}
```

续接已有三维周期 VASP 路径时，全固定行允许相对 00 像作整数晶格平移。预览将这些行还原到 00 像附近，不包裹移动原子，不重新插值。核对 `neb_restart.contcar_sha256` 时使用原始文件；真实固定层漂移、约束不一致或与完整 OUTCAR 末帧不符仍会阻止续接。

对照 `neb_restart.incar_overrides` 的 before 和 after 填写实际变更理由。沿用父参数时省略示例中的覆盖项和对应理由。继承时若父 INCAR 缺少会被模板自动加入的参数，按 neb_inheritance_requires_explicit_profile_values 提示核对后显式选择。查看 prepare_stages.local_generation.missing_incar_parameter_reasons 补足缺项。band_history 按共同步列出最大力和最大相邻磁矩差，逐原子排名只对应最新完整步。

生成脚本在计算节点记录 CHEM_FP。用下文 vasp_inspection 的单作业失败回读检查 failure_diagnosis.startup.fingerprint，对照二进制与脚本 SHA-256、节点、CPU、启动器版本、动态库解析路径、内存限制和 INCAR 并行标签。缺项表示探针没有取得证据。启动器版本不能代替链接的 MPI 版本，INCAR 参数不能代替实际分组。日志中的输入摘要用于比较，逐文件身份以预检为准。

用上面的 `vasp_inspection` 查询路径根目录。摘要模式下 `neb_progress[workdir]` 按 INCAR 的 IMAGES 汇总 1–32 张中间图像，排除两端。这是目录快照，复用目录时先核对作业身份和文件时间。检查 image_sequence_verified、unknown_images 和 abnormal_images。电子步区间描述当前迭代，完成步数不同才按最少完成步标记 lagging_images。仅在图像步数一致、日志无异常且都有 LOOP 实测时间时，参考 fastest_last_loop_images 和 slowest_last_loop_images。连续采样须核对同一作业、同一分配及时间顺序。相同离子步内电子步增量少不能证明停滞，需结合日志更新时间和 LOOP+ 复核。仅在同一已完成步比较内部峰位。`electronic_failure_images` 非空时保留逐像读数，不列能量峰；`electronic_unconfirmed_images` 表示尾部没有该步末轮电子收敛证据，不能据峰位认定已收敛。能量用 OSZICAR F（eV），NEB 优化力来自投影后的优化器记录（eV/Å）。缺失时按未知处理。采样路径的 path_quality 提供从零开始的峰位、端点峰标记和相邻间距。用下文完整解析和资格检查确认收敛。

查看 `image_electronic_steps` 和 `electronic_step_range`，逐图核对 `oszicar_electronic_step` 与 `outcar_electronic_step`。后者可能已进入下一电子步，前者只计完整记录。核实日志明确写出 ScaLAPACK 关闭，再用同一作业两次观测的 `scf_step_deltas` 判断推进。短尾缺号、静默或仅进入主循环均不能判定停滞或收敛。

监控只在同一站点、作业、分配和目录的两次连续观测间比较图像。每张中间图像都在同一离子步内且电子步推进量不同时，`scientific_progress[].neb_progress` 会保留逐图增量和 `least_scf_advance_images`、`most_scf_advance_images`，即使本轮没有产生提醒。电子步数增量不能替代单步计时。目录冲突、倒序快照、缺失步骤和跨离子步不提供该比较。

单作业失败后用项目 status 加 `include_progress=true`。核对 `failure_diagnosis` 的来源、阶段、退出码和 `signal_count_unit`。`ranks` 按 MPI rank 去重，`records` 按匿名记录计数，`mixed` 含两者。同一 rank 如对应不同 PID，先核对启动次数与作业分配，不能把它们当成同一进程的重复行。`logs[].scan.counts` 为匹配行数。首个信号按日志可见顺序排列。扫描最多 64 MiB，截断、进程信号冲突或重复启动时检查完整日志与分配记录，不能据此重投。SIGKILL 可能来自 MPI 清理。

项目总览的 `repeated_signals` 按 `comparison_scope` 区分同阶段同首信号与两信号共现。两组可重叠，不可加总。核查结构、模块、栈、MPI 和动态库，仅在首轮段错误时评估关闭 ScaLAPACK。逐项对照历史成功配置，`recovery` 仅给出候选，不自动重投。

保持初始几何时，将原始和候选本地输入分别放在不同目录。以下只读比较核对根 POSCAR、KPOINTS、POTCAR 和所有图像 POSCAR 的 SHA-256，INCAR 仅允许调整正整数 NPAR 和关闭 LSCALAPACK。失败时检查缺失文件、重复标签和参数差异。通过后仍须验证资源与分组、确认旧作业终止、使用新目录预检。重投后连续两次逐图核对推进。使用 CONTCAR 续算请走下文 continuation。

对项目已记录的远端 NEB 调用下例。预览会刷新作业状态并比较本项目同一目标、根目录和相同路径的最多三个已完成任务。比较启动指纹，缺失字段保留未知。历史计时排除重复作业、复用目录和不同输入。要求每图已回收并经哈希验证的 OUTCAR 与 OSZICAR 都可用、日志闭合、各步对齐。取每步最慢的 LOOP+ 秒数再求整段平均，按 MPI 布局分组比较中位数。只作参考，不自动改资源。local_restart 仅检查已回收的本地图像。电子检查点通过头部检查仍需核实方法和并行兼容性。

```json mcp=vasp_neb_runtime_recovery case=inspect_retry
{"server":"vasp","tool":"vasp_neb_runtime_recovery","arguments":{"project_root":"/path/to/project","task_id":"neb-parent","execute":false,"strategy":"combined"}}
```

仅当已获重投授权、原作业终态和目录匹配、首发段错误且每张图像确认尚无完整离子步，才可传 execute=true、expected_job_id、project_lease_path 和明确选择的 strategy（stack、disable_scalapack 或 combined）。只调整软栈限制或关闭 ScaLAPACK，保留原始输入与远端 POTCAR 的身份。每个原作业仅一次，使用独立子任务，禁止递归重试。回执不明或保留记录已存在，按 child_task_id 对账。检查 background_monitor 注册结果，按同一分配的两次快照核对 neb_images_advanced 或 neb_stall_suspected。通过原故障点和最终收敛分别判定。

零步证据须为每张图像实测的整数 0。缺测、布尔值或浮点占位值均需重新检查进度。任一图像已有第 2 个或更晚的电子步（`advanced_scf_images`）、日志重启或存在有效 CONTCAR 时，先检查原任务和续算结构，停止首轮启动修复。作业专属日志的 `job_log_scf_max` 也能排除首段故障，不能将该值分配给每张图像。 若 `launch.job_log_ionic_footer_seen` 为真，即使尾部只剩 `DAV: 1`，也不要按零步重投。看到 `job_log_ionic_progress_review_continuation` 时逐像核对原始输出和续算结构；作业总日志本身不能确定哪张图像推进或是否收敛。

预览的 `planned_input_comparison` 仅使用父任务记录的 POTCAR 摘要。8 张中间像需核对除 INCAR 外的 13 份输入，重投前在新目录核验全部哈希。若回执缺少有效子作业号、与父号重复、仍标为预览或自相矛盾，先按子任务目录和调度记录对账，不可再次提交。即使 `submission_performed=true` 也须另查子作业日志和每图电子步推进。对该子任务调用上述预览时，`launch.scalapack_log` 仅依据完整作业日志内单次启动的明确启用或关闭消息。缺失、冲突、截断或只有 INCAR 指纹时保留未知。组合调整不能证明单一成因。

```json mcp=vasp_neb_input_consistency_gate case=runtime_retry
{"server":"vasp","tool":"vasp_neb_input_consistency_gate","arguments":{"initial_poscar":"/path/to/retry/00/POSCAR","final_poscar":"/path/to/retry/09/POSCAR","neb_images":8,"incar":{"IMAGES":8,"LSCALAPACK":".FALSE."},"recovery_source_dir":"/path/to/original"}}
```

本地 [VTST nebbarrier.pl](https://www.henkelmanlab.org/vtsttools/scripts.html) 的 `sampled_only` 结果仅给出采样峰相对两端的能差。核对正反方向、编号、几何和步号。目录别名、符号链接或重复 IMAGES 声明会阻断采样峰判定。即使采样曲线完整，也需另核对整带收敛及势垒资格。

用 output_activity 筛查长时间无输出。仅对同一运行中的作业比较连续快照。静默超过 900 秒且超过已知最近电子步耗时的十倍时，按全部或部分图像提示。同步等待、缓冲和慢步都可能引起静默。不得据此自动取消。

VTST 回执的 `recent_perpendicular_and_optimizer_ev_per_ang` 是最近十对完整记录，每对依次为垂直力和优化器最大力。对应步号见同序的 `recent_force_ionic_steps`；缺号不按列表位置推算。末步截断时历史仍可读，但不能把上一完整步当成本步。核对当前帧时看 `latest_ionic_step` 和 `latest_perpendicular_and_optimizer_ev_per_ang`。Excel 的 F、G 列只采用当前帧，缺值留空，I 列列出可读的 OUTCAR 步号。逐像步号不一致或无法与 neb.dat 对齐时，不用这些力判断整带收敛。`lclimb_reported` 仅表示 VASP 打印的设置。

## 路径导出与鞍点候选

在收齐路径后，write=true 将相对能量图、采样数据和可用的唯一内部峰候选结构写入全新的 neb-report 子目录。已有目录会拒绝覆盖。核对端点 POSCAR、内部 CONTCAR、同一轮 neb.dat 及原子顺序。周期最小镜像位移转角超过 90°、重复图像、距离小于共价半径和的 0.6 倍均为复核提示。局部极小值需另做优化。候选结构必须继续通过下文的能垒、虚频方向与两侧下坡检查。

独立安装复用 requirements-extras/visualization.txt 导出图表和 Excel，几何筛查复用 requirements-extras/chem_compute_vasp-modeling.txt。若缺少建模依赖，仅解读能量及力，不能据此确认结构。spacing_outlier_after 标出相邻反应坐标间距小于中位数一半或超过中位数两倍的位置。这个经验筛查不改变能垒资格。

```json mcp=vtst_neb_summarize case=export_band
{"server":"vaspkit-vtst","tool":"vtst_neb_summarize","arguments":{"workdir":"/path/to/collected-band","write":true}}
```

```json mcp=vtst_neb_summarize case=sampled_profile
{"server":"vaspkit-vtst","tool":"vtst_neb_summarize","arguments":{"workdir":"/path/to/collected-band"}}
```

对照 `current_output_review`：`behind_highest_step` 仅说明中间像步号落后，不能单凭它认定运行慢；`missing_current_force_pair` 提醒本步缺垂直力或优化器力。端点单独看 `images[].endpoint_force_frame`，按 POSCAR 原序与末步力表比较，先核对原子映射和来源。`energy_comparison` 对整条路径分别比较 TOTEN 和 σ→0，允许统一平移能量零点，按打印精度核对，不逐像混用。数值吻合不证明 neb.dat 属于当前运行，缺完整能量列也不能证明过期。明确冲突时状态为 `partial`，有效的采样能差、曲线和表格仍可查看及导出，不按冲突数据导出候选结构。回收相同离子步的中间像，核实端点后重新生成 neb.dat。

端点位置不符时看 `images[].endpoint_force_frame.row_review`。原序最大差已按 POSCAR 晶胞取周期最小镜像；`first_changed_rows` 仅列前 12 对 OUTCAR 行号与最近 POSCAR 位点（从 1 起）。最近位点即使一一对应、残差很小，也不证明同种原子身份。位点重合、非一一对应或跨 POSCAR 元素时不采纳重排。找回端点原算例的输入和末步结构，核对晶胞、元素、约束及全路径原子索引；不要只改一端的行序消除警告。

查看 `current_output_review.internal_peak_history`，按步号对齐各中间像最近十对力记录中的完整力表和离子能量，分别看 TOTEN 与 σ→0 的最高像（含并列）。只有 `current_for_all=true` 才是各像当前步。不同步时不拼接各像末值核对能量；检测到运行重置次数不一致时不合并历史。相同步号不能证明同批次或电子收敛。内部最高像不含两端，也不替换 neb.dat 的采样峰和端点基准。

Before using `TS-candidate.vasp`, inspect `geometry_review.candidate_review`. The sampled internal peak selects an image, not a proven saddle or a geometry–energy pair. Where available, the report compares that CONTCAR with the same image’s last complete OUTCAR force table and its POSCAR constraints. A coordinate mismatch can mean CONTCAR contains the next update. Review the source, largest displacement and atom index; a conflict suppresses the candidate file, not the sampled profile. Missing evidence is marked unavailable.

`barrier` and `reverse_barrier` are the sampled maximum minus each endpoint in eV. [Indexed VTST rows](https://cndaqiang.github.io/2018/12/07/NEB/) contain image, distance (Å), energy (eV), tangent force (eV/Å) and optionally a numeric label. Two-column profiles require coordinate then energy (eV). Resolve incomplete, ambiguous or reordered rows from the original path and regenerate the profile before using it. Inspect missing image outputs and `max_force` (raw Cartesian eV/Å from a complete force table) separately. A sampled maximum alone cannot establish convergence, an interpolated peak or a saddle.

When available, CHECK image field `contcar_force_frame` compares the selected CONTCAR to the final evaluated OUTCAR force positions under periodic translations. Fixed endpoints use POSCAR first (see `poscar_force_frame`); if unavailable the directory parser can still report a CONTCAR. Check `structure.source_file` before pairing endpoint frequencies. If an internal CONTCAR is missing or unreadable, check the selected POSCAR against the evaluated positions too: it may be the starting guess. A different CONTCAR frame may be a proposed next geometry. The sampled energies remain readable, but `contcar_force_frame_mismatch` or `poscar_force_frame_mismatch` on any image, including a nonpeak image used for path spacing, blocks barrier qualification and its frequency inputs. Recover the evaluated structure for the named image and refresh the observation and analysis together. Inspect the atom index and maximum position difference (Å). An omitted comparison does not verify the frame.

In `vasp_neb_check`, `electronic_stop` distinguishes `ediff_reported`, `unconfirmed` and `failure_reported`. A missing field in an older receipt is not positive evidence. If any image, including an endpoint, reports `outcar_final_electronic_failure`, inspect the last electronic cycle before reusing its energy. Even with an ionic accuracy marker, the qualification gate retains the absolute readings but withholds the relative profile, transition image and barriers.

For each recovered NEB image, `final_energy_ev` is the free energy (OUTCAR TOTEN, [OSZICAR F](https://www.vasp.at/wiki/index.php/OSZICAR)). `energy_sigma0_ev` holds the OUTCAR zero-smearing extrapolation, checked against E0 when available. Use the reported `energy_convention` for both endpoints and all internal images. If one convention is incomplete, recover that output before forming the corresponding barrier.

If an image has inconsistent records or a later electronic cycle pending, keep the observations for diagnosis and recheck the paired logs. On different internal step numbers, recover a common completed step before reading a peak or barrier. A missing tangent force leaves the path unqualified even when the raw Cartesian force is small.

For [NEB](https://www.vasp.at/wiki/index.php/Nudged_elastic_bands), match ordered atom identities and fixed sites before `vasp_modeling_neb_interpolate`. Retain the reviewed path manifest locally. Project staging verifies the numbered POSCAR files on the target. Set `remote_root` to the actual authorized root for remote reads.

For `IMAGES=N`, the endpoints are `00` and `N+1` with two-digit numbering. With `IMAGES=2`, directory `02` remains internal if `03` is missing. Both local and remote reads retain available images and flag `missing_neb_image:03`. Resolve unexpected directories or duplicate declarations (`neb_images_invalid`) against the original input before reusing a path.

```json mcp=vasp_parse_neb case=remote_indexed_path
{"server":"vasp","tool":"vasp_parse_neb","arguments":{"backend":"remote","target":"cluster-alias","remote_root":"/authorized/project","remote_workdir":"/authorized/project/calculations/h3-band_01"}}
```

Check `neb_optimizer_max_force_ev_per_ang` alongside the raw Cartesian maximum. Fixed atoms and the path tangent can contribute to the latter. For a restart, check both endpoint POSCARs and each internal CONTCAR in the new order. A blocked local preview can still provide `geometry_review.images` for a project with a remote-only POTCAR. Keep the PAW data on the authorized machine and resolve the missing inputs before staging. A preview never submits a job.

```json mcp=stage_vasp_neb_continuation case=neb_collected_preview
{"server":"vasp","tool":"stage_vasp_neb_continuation","arguments":{"source_root":"/path/to/project/03_计算/h3-band_01","staging_root":"/path/to/project/03_计算","task_id":"h3-cont","neb_images":3,"submit_script_name":"submit.sh","dry_run":true,"write":false}}
```

If the band job only produced internal outputs, keep the two endpoint jobs separate. `endpoint_output_missing` in the standalone analysis is expected. Use the local project task IDs below to review a collected constrained H₃ transfer with one mobile H. Replace the IDs and mode count for the actual project. Each role must resolve to its own latest calculation and verified inputs and collection, with common PAW datasets, k mesh, geometry mapping, constraints and compatible method. Recollect a stale role or select the matching task. For electronic review alone omit both endpoint frequency IDs and the temperature.

```json mcp=vasp_task_family_check case=neb_project_tasks
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/project/03_计算/h3-band_01","task_family":"neb","mode":"acceptance","expected_frequency_modes":3,"temperature_k":298.15,"reuse_observations":true,"saddle_review":{"force_limit_ev_ang":0.02,"min_overlap":0.9,"project_tasks":{"path":"h3-band","initial":"h3-a","final":"h3-b","transition_frequency":"h3-fd-s","initial_frequency":"h3-fd-a","final_frequency":"h3-fd-b"}}}}
```

For `barrier_peak_not_unique`, inspect the ordered absolute energies. Keep the sampled profile, resolve the tied images with additional path or saddle evidence, and requalify before preparing the transition Hessian. Do not choose the first maximum.

Read `details.saddle` for the TOTEN barriers, signed projections and fixed-geometry harmonic Helmholtz corrections including ZPE. This supports constrained path review. Gas standard states and downhill connectivity need separate evidence. For `vasp_neb_qualify_barrier` inspect `energy_convention` before comparing endpoints. [OSZICAR](https://www.vasp.at/wiki/index.php/OSZICAR) F corresponds to TOTEN, while E0 corresponds to the zero-smearing extrapolation used by pymatgen NEBAnalysis. Compare the matching endpoint field.

With `reuse_observations`, inspect `details.saddle.frequency_replay` for the transition summary and mode vector. The byte counters cover those reads only. The project still checks the task, prepared input digests and collected artifacts. Resolve `saddle_task_preparation_mismatch` by selecting the calculation that used those inputs. For a separate harmonic request, an external structure copy must agree byte-for-byte with an existing POSCAR beside its frequency OUTCAR. On `frequency_collected_poscar_conflict`, recover the input from that run and repeat the geometry check.

The saddle force limit applies to the endpoints and the peak. On the remaining images, the reported active Cartesian force may include a component along the path. Check the NEB convergence evidence separately and verify whether climbing was enabled in the actual band run.

Use the same task authority as the original collection. If a task cannot be resolved, check the project root, current calculation ID and retained collection with `chem_compute_project_tasks`. When only the PAW file is absent locally, the matched project input hashes can support read-only review with `potcar_identity_from_verified_project_inputs_only`. The standalone local `input_check_status` remains blocked for a fresh launch until its inputs are complete.

缺绑定时查看 `details.saddle.missing_task_roles` 和 `next_call`。在原项目记录所在环境执行返回的只读查询，核对每个角色独立的当前计算、调度终态及回收目录。若归档已有完整频谱，先恢复正确绑定，避免重复计算。按约束后的活动自由度填写 `expected_frequency_modes`，本例仅一个 H 可动，共三模。要求谐振动修正时必须一起提供两端频率任务和温度。核对 `details.saddle.harmonic` 的状态，受约束路径的 `review` 无法单独证明真实反应连通性。

For NEB, require these before submit:

- Initial and final structures have the same atom count.
- Initial and final structures have the same element order.
- `IMAGES` matches the declared image count.
- `ISIF` does not allow unintended cell changes.
- `LCLIMB`, `SPRING`, and VTST optimizer settings are explicit or recorded as warnings.
- NEB output parsing never substitutes for NEB input validation.

用已有的两个 CONTCAR 时，先按初态行序核实终态零基行号。下面仅交换终态前两个同种原子的对应；不按最近距离猜测。晶胞须相同，约束按给定对应逐轴核对。若只是元素块顺序不同，且每个元素各占一个块、数量相同，新插值可按显式对应将终态排成初态顺序。例如初态 H H Cu，终态 Cu H H，初态第一个 H 对应终态最后一个 H，则传 `[2,1,0]`。此时 `raw_endpoint_species_order_compatible=false`，只能使用映射后的图像，按初态元素块顺序核对 POTCAR；原始文件不互换，原文件检查和续算仍要求元素块顺序一致。仅声明的周期轴允许等价晶格平移。全固定原子保持初态表示，部分轴固定暂不生成本地插值，避免丢失这些约束。

```json mcp=vasp_neb_input_consistency_gate case=relaxed_endpoints
{"server":"vasp","tool":"vasp_neb_input_consistency_gate","arguments":{"initial_poscar":"/project/03_计算/initial/CONTCAR","final_poscar":"/project/03_计算/final/CONTCAR","neb_images":2,"incar":{"IMAGES":2,"ISIF":2},"interpolation":{"request_id":"h-hop","periodic_boundary_flags":[true,true,true],"final_indices_for_initial_zero_based":[1,0,2],"shortest_cartesian":true}}}
```

核对两端 `source_sha256` 与原任务以及显式映射，确认采用最短周期笛卡尔位移或改为 `shortest_cartesian=false` 沿未包裹坐标直接连接。将返回的 `interpolation_call` 原样交给 `chem_compute_call_tool`，检查 `neb_path` 的端点、候选及固定组，再将完整路径交给项目准备预览。首轮路径传 `neb_path`，不同时传 `neb_restart`。显式指定本地授权的 `input_bundle_arguments.potcar_path` 和赝势族；仅远端有库时，远端只预览须显式 `defer_potcar=true`，不能与本地来源并用。此调用使用已读取的快照；端点若变更须重新核对。仅做原文件核查时省略 `interpolation`，同序同元素不证明身份正确。

对初始插值先看 `geometry_review`。斜胞采用 `shortest_cartesian=true` 时只用声明为周期的晶格向量找最近像，倾斜真空向量不会用来绕行，端点仍保留原晶胞和坐标。非三维周期的 `model_snapshots_only` 只按声明的边界检查建模快照；即使几何通过，`vasp_image_blockers` 仍会提示不能直接写 VASP 图像。除检查每张像外，也检查相邻线性插值段中途的原子间距。`vasp.neb.linear_segment_collision` 给出像对、原子编号、距前一像的线段比例和最小距离（Å）。即使采样点均无重叠也要先复核映射与走向，必要时另选合理路径，不能靠增加像数消除真实穿越。此项不把已优化路径假定为直线。

直接向 `vasp_modeling_neb_interpolate` 提供已对应的建模快照时，若两端固定原子仅在周期轴上相差整数晶格平移，可显式选 `shortest_cartesian=true`。此时保留两端原坐标，固定原子的中间像沿用起点表示；非周期轴上的平移、固定原子的真实位移仍会阻止插值。沿未包裹坐标直接连接时必须先核对固定原子的表示一致。只有三维周期快照可继续生成 VASP 图像，不能为了写文件补改周期声明。

The registered `vasp_neb_input_consistency_gate` checks the endpoint atom counts and species order. Supply one `IMAGES` integer from 1 through 32, excluding both endpoints. This is the supported Chem Compute path size. Duplicate keys after case normalization, invalid counts and disagreement with `neb_images` block the check. Match the directory sequence to the original input before retrying. Review warnings for non-`ISIF=2`, missing `LCLIMB`, and `IBRION=3` without `IOPT`.

项目准备、暂存及提交复核均使用上述 1–32 张中间图像的范围。本地建模仍可保留更长路径。上传前核对路径中的图像数和最终 INCAR 唯一的 `IMAGES` 声明。遇到 `neb_candidate_invalid` 先核查所选路径与本地 `neb-path.json`。遇到 `neb_input_tree_read_failed` 或 `neb_input_tree_truncated` 时重新读取原目录，核对每张图像及回执，切勿凭残缺输出重投。

## 鞍点与能垒

When `vasp_task_family_check` returns `needs_attention`, the router reports `call_status="ok"` and `result_status="partial"`. Inspect `blockers` and `details.retry_internal_images` before using a barrier. For a directory series keep the `ready` results and inspect the `retry` rows individually. A missing image may only need collection.

For a collected fixed-cell CI-NEB path, discover `vasp_task_family_check` and pass these arguments to `chem_compute_call_tool`. Replace the directory and use the expected mode count and force threshold for the actual active subspace. The one-mode example is an isolated parser fixture.

```json mcp=vasp_task_family_check case=neb_saddle
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"backend":"local","workdir":"/path/to/collected-neb","task_family":"ci_neb","expected_frequency_modes":1,"saddle_review":{"min_overlap":0.9,"force_limit_ev_ang":0.03},"reuse_observations":true}}
```

Read `details.retry_internal_images` and the individual `image_observations` before reviewing the saddle. Match image indices, executed cells, constraints and complete ionic frames. The force threshold is in eV/Å and uses the projection onto the allowed lattice directions. Inspect both signed neighbor projections and the forward and reverse electronic barriers before requesting thermal corrections. For kinetics, use `vasp_neb_qualify_barrier` with bound frequency geometries and ordered downhill segments on both sides. Check `observed_lattice_count` in each downhill segment. A value of zero leaves the executed cell unverified by lattice records. Review the first failed segment and use its saved task identity to reconcile or recover the evidence. Missing output can be collected again for that image or segment while unchanged local observations are reused.

Use minimum-image displacements for paths that cross the cell. For a bent path, check the projections on both segments adjacent to the saddle. The mode vector must be complete and belong to the same frequency OUTCAR used for the barrier review. If the vector is repeated, incomplete or comes from a changed log, recover the complete frequency output. Thermal endpoint comparison requires a common energy convention. For a sigma-to-zero adsorption record, pass its bound TOTEN in `neb_reference` and check reaction-energy closure in eV per cell.

For Dimer, pair the final structure with a frequency calculation in `vib/` using the same declared electronic method, k-point mesh and PAW datasets. Set the expected mode count of the actual active subspace. A changed INCAR method or a spectrum with more than one imaginary mode blocks this check. Recover the matching inputs and output in `vib/` before retrying. Direction still needs a path or downhill review.

```json mcp=vasp_task_family_check case=dimer_frequency
{"server":"vasp","tool":"vasp_task_family_check","arguments":{"workdir":"/path/to/collected-dimer","task_family":"dimer","expected_frequency_modes":2,"temperature_k":300}}
```

Use `review_artifacts_by_image` to locate the specific files to inspect or collect for a failed image. Direction review binds the ordered image identities and rejects reuse of a downhill OUTCAR across segments. With `harmonic_correction.temperatures_k`, each NEB temperature row reports the forward and reverse vibrational internal-energy and entropy changes and the corrected activation free energies.
Pass one geometry path for every observed image ID. A length mismatch returns `expected_image_ids`. A missing or mismatched geometry returns `retry_images` keyed by image ID. A blocked direction withholds endpoint rates. Once recovered, check that the endpoint comparison returns the common CHE conditions for that temperature.

For fixed-cell activation enthalpies, populate this request with the qualified NEB request, three bound frequency POSCARs beside their corresponding OUTCARs, and the mode count for the common vibrational subspace.

```json mcp=vasp_neb_qualify_barrier case=neb_enthalpy
{"server":"vasp","tool":"vasp_neb_qualify_barrier","arguments":{"request":{},"harmonic_correction":{"temperature_k":300,"temperatures_k":[200,300,400],"expected_mode_count":2,"initial_outcar":"/path/to/initial/OUTCAR","transition_outcar":"/path/to/transition/OUTCAR","final_outcar":"/path/to/final/OUTCAR","frequency_structures":{"initial":"/path/to/initial/POSCAR","transition":"/path/to/transition/POSCAR","final":"/path/to/final/POSCAR"},"fixed_cell_enthalpy":{"pressure_gpa":1,"reference_state":"fixture:fixed-cell"}}}}
```

The enthalpy uses absolute NEB energies in the reported convention, harmonic vibrational internal energy and the declared common `pV`. At fixed cell the pressure term cancels from activation and reaction differences. This scope covers the supplied fixed geometry and vibrational subspace. For the periodic kinetics handoff, use the `enthalpy_evidence` map at the matching temperature and reference state. It already includes ZPE. A TST estimate with `downhill_evidence_status="unavailable"` carries endpoint closure and any independently reported mode-direction evidence. Review both downhill trajectories for connected-path evidence and inspect the executed cell status.

Set `harmonic_correction.reuse_frequency_observations=true` to reuse validated spectra and the transition mode across temperatures and processes. Read the per-state `frequency_replay` counters. Add `frequency_input_sha256` from the reviewed preparation receipt to require matching collected INCAR, KPOINTS and POTCAR for each state. You can bind only the states with reviewed input digests. Missing state digests and files return `retry_frequency_artifacts` by role and filename, preserving verified spectra while withholding corrected barriers. Review executed method echoes separately if needed.

When a frequency OUTCAR is missing or incomplete, use `harmonic_barriers.retry_frequency_states` to identify its role, resolved path and reason. Recover that output through the bound task and repeat the request with frequency reuse enabled. The report lists the other parsed roles in `ready_frequency_states` and defers barrier evaluation until all three spectra are available.

If all three spectra can be read but the geometry or prepared input hashes fail, use `harmonic_barriers.retry_frequency_artifacts`. Each role lists the affected files, and a prepared-input mismatch includes the expected digest. Recover those files together with their run's provenance, then repeat. Use `frequency_replay` to confirm the unchanged spectra were retained. Barriers and endpoint kinetics remain unavailable until the requested bindings pass.

For an incomplete downhill trajectory, read the failed direction's `retry_directory` and `review_artifacts`. Verify the task and segment at that directory before recollecting. A method disagreement may require checking INCAR, KPOINTS, POTCAR and the executed OUTCAR together. The TST response includes the temperature used for both directional rates.
For each downhill segment, `effective_settings` lists supported INCAR tags echoed in OUTCAR, including SOC, Hubbard U, and hybrid settings when printed. A differing echo for an explicit segment setting blocks the affected direction. Recover that segment's matching inputs and log, then retry with `reuse_observations=true` to retain unchanged segment observations.

## 对照结构与态密度

For matched clean and adsorbed surfaces discover the full schema for `electronic-post` → `sumo_band_dos_render`. Use the options below with your local `workdir`, `dos_batch` and `dataset.files`. Supply the two XML paths and SHA-256 values, the facet and a one-based clean-to-adsorbed atom map. Add `dataset.components` for the companion files you want to compare. Set `detail=false` to read group membership and blockers before requesting CSVs.

```json mcp=sumo_band_dos_render case=paired_descriptors
{
  "parse_only": true,
  "dataset": {
    "paired_groups": true,
    "detail": true,
    "dos_window_diagnostics": true,
    "dos_windows": [{"reference": "fermi", "window_ev": [-0.5, 0.5]}]
  }
}
```

One adsorbed XML gives a spectrum, not a change. Supply an independently calculated clean slab XML in `dataset.files[ID].pair.clean` (id, relative path and source_sha256), using a compatible cell, method, sampling, spin and projection basis. State whether removing the adsorbate leaves a frozen substrate or a separately relaxed slab; the latter comparison includes structural effects. Resolve missing settings from the source records, not assumed defaults. Neither a gas reference nor a final adsorption energy is required for a PDOS difference.

For example, clean Fe rows 1,2 may correspond to adsorbed Fe rows 2,1 followed by H row 3. Declare `adsorption.atoms=[3]`, `pair.clean_to_adsorbed=[2,1]` and select adsorbed row 2 to compare against clean row 1. Do not infer the map from species or distance. Supply matching `samples[].evidence.structure` and `pair.structure` when available. Review `dos_calculations_1based` and `dos_frame_issues`: each side uses its own spectrum geometry and SCF check. A later step without DOS need not invalidate a Fermi-referenced spectral comparison, but its energy and companion files are not automatically linked to the earlier spectrum.

For side-specific comparisons, `pair.clean_surface` can declare the clean slab cut separately. Use the same oriented normal on both sides of the pair. Set `pair.projection_frames` only when the actual Cartesian axes are known for both runs. Directional orbital and spin differences with incompatible frames remain missing. Scalar complete-shell DOS and spin sums remain available when their source channels are complete. Diagonal orbital populations cannot recover off-diagonal coherences.

Read `paired_changes.records` for clean and adsorbed values, their difference, the unit, and the reason a feature is missing. DOS windows are in eV. `cell_dos_normalization=per_area` applies the a–b cell area to total DOS state counts only. A vacuum-referenced window requires a flat plateau on the chosen side. Conflicting potential definitions invalidate the vacuum-based difference, and an unreported definition remains unknown. A failed plateau on the opposite side can leave the chosen side usable. A magnetic sign change on mapped sites leaves spin-resolved differences unverified. Bond comparisons require the same mapped periodic bond and orbital basis. Directional orbital comparisons also require a common orbital frame.

For `dataset.components=["moments"]`, use the final electronic iteration's local projections, not the cell integral. A missing final table or conflicting reprint leaves the affected difference unknown. Check the matching OUTCAR and SCF convergence before interpreting the projected moments.

For collinear PDOS, inspect `projection_error` on the affected spin. One valid spin remains available, and the sum requires both. DOS integration uses the piecewise-linear curve on its original energy knots and interpolates at the requested boundaries. SOC and noncollinear inputs are outside this collinear descriptor model. Explicit atom indices or mapped sites let the reader skip unrelated projections while preserving the original atom order.

For native DOSCAR inspection, bind the source by its SHA-256. Use its own Fermi level as zero. For PDOS, supply the actual orbital-column order and spin layout from the producing run. Element selection also requires a hash-bound POSCAR or CONTCAR in the same ion order. The file proves the ion count and column width. Ordered species and the origin of the declared basis still require upstream evidence. For a noncollinear layout, the signed components retain the run's spin frame and have no band-center or bandwidth values. Check actual `SAXIS` before interpreting their directions.

```json mcp=sumo_band_dos_render case=native_doscar
{
  "parse_only": true,
  "doscar": {
    "window_ev": [-0.5, 0.5],
    "near_fermi_ev": 0.25,
    "occupied": true,
    "persistent_cache": true,
    "projection": {
      "element": "Ag",
      "orbital_columns": ["s", "d"],
      "orbitals": ["d"],
      "spin_mode": "collinear"
    }
  }
}
```

Supply `workdir`, `doscar.source` and `doscar.structure` for the files being read. With `occupied=true`, `below_fermi_window_states` integrates the reported DOS in the portion of the requested window below the Fermi level. It uses a zero-temperature cutoff. Smearing occupations and the tabulated VASP integrated DOS can differ. Change integration limits without re-reading the verified selected spectra. A mismatched projection grid, truncated block or changed file digest blocks the read. Recover the complete matching files and verify their digests before retrying. [VASP DOSCAR format](https://vasp.at/wiki/index.php/DOSCAR)

```json mcp=sumo_band_dos_render case=doscar_xml_comparison
{
  "parse_only": true,
  "doscar": {"window_ev": [-0.5, 0.5], "persistent_cache": true, "normalization_check": true}
}
```

Add `doscar.compare_xml.source` with the XML path and digest. Compare the integrated states in the same Fermi-relative window on each native grid. The tool checks ion count, Fermi level, and collinear spin layout. For projected comparisons, also supply `doscar.structure` and the explicit orbital selection so the XML can resolve the same atoms and orbitals. Missing XML projections leave the comparison unavailable while preserving the DOSCAR measurement. An agreement only verifies the compared observations. Bind the original task receipts before treating both files as one run.

## 能带与投影

With `normalization_check`, compare the selected and total DOS integrals against the change in the tabulated integrated total DOS. These values are in states per cell. Projected sums depend on the reported basis and can differ from the total. The signed magnetic components have no total-DOS denominator. Keep a missing window result empty and use bounds covered by the file. Select each orbital once, using a shell total or its individual components.

```json mcp=pyprocar_band_dos_render case=native_procar_selection
{
  "parse_only": true,
  "observation": {
    "atom": 1,
    "orbital": "d",
    "fermi_ev": 2.0,
    "spin": "down",
    "kpoints_1based": [2],
    "bands_1based": [1],
    "persistent_cache": true
  }
}
```

Supply `workdir` and `observation.source` for PROCAR or PROCAR.gz. The tool returns energies in eV relative to the supplied Fermi energy and the dimensionless orbital weights on the requested indices, in file order. Use a Fermi value from the matching run. The reader validates complete projection tables. Restore the matching file and retry with the current digest if the source changes.

```json mcp=pyprocar_band_dos_render case=native_procar_noncollinear
{
  "parse_only": true,
  "observation": {
    "atom": 1,
    "orbital": "d",
    "fermi_ev": 2.0,
    "noncollinear": true,
    "kpoints_1based": [2],
    "bands_1based": [1],
    "persistent_cache": true
  }
}
```

For the native noncollinear layout, `projected_magnetization` contains the signed `mx`, `my`, and `mz` projections in the calculation's frame. Verify `SAXIS` from the matching run before comparing directions across samples. An incomplete component table or phase-resolved layout blocks this read. [VASP PROCAR format](https://vasp.at/wiki/index.php?title=PROCAR&oldid=35404)

标量 `ISPIN=1` 的 PROCAR 占据包含两个自旋。对照时将 XML 占据乘以 2，分自旋和自旋量分量保持原值。检查 `xml_to_procar_factor` 与文本舍入容限，并另行核对文件来源、k 点和费米能。数值吻合不能证明同源。参见科学分析 Skill 的 `procar_xml_scalar` 示例。

```json mcp=pyprocar_band_dos_render case=procar_xml_spinor_comparison
{
  "parse_only": true,
  "observation": {
    "atom": 1,
    "orbital": "d",
    "fermi_ev": 2.0,
    "noncollinear": true,
    "kpoints_1based": [2],
    "bands_1based": [1],
    "persistent_cache": true,
    "compare_xml": {
      "source": {"id": "xml", "path": "vasprun.xml", "source_sha256": "0000000000000000000000000000000000000000000000000000000000000000"},
      "include_cartesian_magnetization": true
    }
  }
}
```

Use the current digests for `observation.source` and `compare_xml.source`. The comparison checks dimensions, k-points and weights, spin layout and Fermi reference, then reports agreement of energies, occupations and projection components at the selected states. `saxis_xml` is the explicit spinor axis recorded in the XML parameters or INCAR section, not a measured moment. Positive rescaling preserves the frame. Conflicting declarations, reversed axes or different reference directions must be resolved before comparing spinor results. A match establishes numerical agreement for the selected states. Use task receipts to bind the files, and compare spin projections from different calculations only with a verified common frame. A missing XML projection leaves the corresponding native values available. Restore the matching XML after a reference or checksum failure. [VASP SAXIS](https://vasp.at/wiki/SAXIS)

With `include_cartesian_magnetization`, all three signed XML components and its explicit `SAXIS` yield one Cartesian vector per selected k-point and band. The verified numerical match of all selected channels also gives `native_cartesian_magnetization` in the same basis with a vector residual. The original signed PROCAR data retain their native spinor frame. Missing XML axes, missing spin components or a comparison mismatch leave the corresponding conversion unavailable. For a fixed-density band run, bind the matching converged static parent with `compare_xml.scf` and use its Fermi level. Tight numerical agreement with the line-mode XML alone leaves that reference unverified. Correct a stale digest or a mismatch in the SCF cell, atom order, method or Fermi energy before using the aligned spectrum.

The band read uses the main XML Fermi value and skips DOS tables. `KPOINTS_OPT` results have a separate grid and reference. If the main block gives conflicting Fermi values, recover the original XML before retrying. For fixed-density bands, retain the corresponding static SCF reference in the band analysis input.

Use `dataset.spectra.selection` to page observations in one energy reference. The atom filter matches the exact one-based atom set of a curve and keeps site sums intact. Set `dos_batch.selections` to the needed atoms, elements and orbitals before parsing. The export energy window keeps native points at both inclusive boundaries. The resulting CSV carries the reference, unit and source digest for each row.

```json mcp=sumo_band_dos_render case=selected_pdos
{
  "parse_only": true,
  "dataset": {
    "detail": true,
    "spectra": {
      "selection": {
        "reference": "E-E_F",
        "quantities": ["dos"],
        "atoms_1based": [1],
        "orbitals": ["s"],
        "window_ev": [-0.5, 0.5]
      }
    }
  }
}
```

## 光谱与多体计算

LOBSTER curves use `E-E_F (LOBSTER)` and optical spectra use `photon`. Run separate selections for those references. A reference mismatch blocks the selection. Use the feature matrix and paired descriptor recipe for training, and use spectral pages to inspect their source curves.

```json mcp=sumo_band_dos_render case=optical_window
{
  "parse_only": true,
  "analysis_batch": {
    "detail": true,
    "persistent_cache": true,
    "samples": [{
      "kind": "optics",
      "id": "optical",
      "path": "optics.xml.gz",
      "source_sha256": "<optical-source-sha256>",
      "response": "density",
      "polarization": [1, 1, 0],
      "photon_window_ev": [0.25, 1.5]
    }]
  }
}
```

Supply the hash-bound XML source fields and use the dielectric comment and Cartesian polarization from the run. The loss integral uses piecewise-linear interpolation at the requested bounds. The detail arrays retain native frequencies inside the interval. The six components describe a symmetric tensor. Use the absorption estimate for transverse principal polarization in a nonmagnetic bulk medium. `method_evidence` reports the recognized algorithm family and recorded optical flags. A GW run alone leaves the response model unspecified. When static and independent-particle flags coexist, inspect the dielectric comment before assigning the tensor's method. A window or polarization change can reuse the verified tensor across local processes with a shared evidence root. A window outside the grid, conflicting declarations, or mismatched real and imaginary grids requires correcting the request or recovering the complete XML. [VASP frequency-dependent dielectric response](https://vasp.at/wiki/LOPTICS) · [VASP ALGO](https://vasp.at/wiki/ALGO)

The optional `max_photon_step_ev` guards against interpolation across a missing or too-coarse segment inside the window. Choose it from the intended grid spacing. `epsilon_imag` is the projected imaginary dielectric response, whereas `longitudinal_loss` is the imaginary part of −1/(uᵀεu) where defined. Use `optical_regime="metal"` for known metals to suppress a finite static limit, and inspect how the source calculation treated intraband response before comparing low-frequency spectra. A reported zero-frequency sample by itself establishes only the tabulated value. [VASP WPLASMAI](https://vasp.at/wiki/WPLASMAI)

For a BSE spectrum, add a hash-bound `optical_reference` pointing to an independent-particle XML of the same ordered geometry. The response comments must match. The comparison uses the common covered photon window, integrates each curve on the union of native knots, and lists differing recorded band-count, cutoff and broadening controls. Recover the correct reference if the cell, positions, response or coverage fails. A spectral difference does not establish a binding energy or converged shift. When an independently verified direct gap is available for the same ordered k-point convention, pass `direct_gap_ev` and `direct_gap_source`. The parser then reports `binding_energy_ev = direct_gap_ev - lowest_reported_transition_ev` only when the transition does not exceed that gap. Without that source, the gap and binding energy remain unknown. [VASP BSE](https://vasp.at/wiki/BSE_calculations)

```json mcp=sumo_band_dos_render case=gw_bse_readback
{
  "parse_only": true,
  "analysis_batch": {"detail": true, "samples": [
    {"kind": "bse", "id": "bse", "path": "bse.xml", "source_sha256": "<bse-source-sha256>"},
    {"kind": "gw", "id": "gw", "path": "gw.out", "source_sha256": "<gw-source-sha256>", "gw_iteration": 1}
  ]}
}
```

Bind the BSE output XML and GW OUTCAR to their own paths and digests. The BSE record reports excitation energies, oscillator strengths as stored, nonpositive transition count and printed band-window controls. Its energy axis is excitation energy. GW detail retains the printed k-point blocks, quasiparticle energies, occupation and renormalization columns where reported. Use `gw_iteration` to select an explicitly numbered table. Check `correction_reference` before comparing energies, since the first column can be the previous QP iterate even when labeled KS. Check `spin_evidence` for incomplete collinear spin blocks or unmatched k-point grids. `convergence_status` remains `not_assessed` until independent convergence evidence is supplied. Recover the complete chosen iteration before making spin-resolved comparisons. A sampled transition and a sampled quasiparticle correction leave the optical gap and exciton binding energy undetermined. [VASP GW output](https://vasp.at/wiki/Practical_guide_to_GW_calculations)

```json mcp=sumo_band_dos_render case=bse_with_gw_direct_gap
{
  "parse_only": true,
  "analysis_batch": {"detail": true, "samples": [{
    "kind": "bse", "id": "bse", "path": "bse.xml", "source_sha256": "<bse-source-sha256>",
    "direct_gap_gw": {"id": "gw", "path": "gw.out", "source_sha256": "<gw-source-sha256>", "gw_iteration": 1},
    "bright_strength_min": 0
  }]}
}
```

The optional GW reference computes the minimum same-spin direct quasiparticle gap from occupations on the matched ordered k grid. Use an explicit collinear calculation with the same geometry and screening lineage. The bright threshold uses the oscillator strengths as stored. If occupation, spin, k-point, or source evidence fails, the BSE transitions remain available on their own. The reported gap difference depends on the sampled k points, GW basis and screening. Cell and run identity remain caller-declared, and observables retain their unassessed convergence status. [VASP BSE calculations](https://vasp.at/wiki/BSE_calculations)

For GW inputs, check the VASP version and whether NBANDS was explicitly set. VASP 6.3 and later offer a single-step route when the supported GW algorithm is used and NBANDS is omitted. In two-step calculations, check the basis, k-grid, spin and the matching WAVECAR and, where required, WAVEDER. Use the actual OUTCAR and the documented version-specific iteration tag to determine what ran. Conventional BSE also needs screening from the preceding GW calculation and explicit checks on the occupied/empty bands and electron-hole energy cutoff. Model BSE uses its own screening parameters. Parsed controls identify what was printed. Scientific checks still require convergence and verifiable parent artifacts. [VASP BSE inputs](https://vasp.at/wiki/BSE_calculations)

```json mcp=sumo_band_dos_render case=many_body_input_review
{
  "workdir": "/path/to/vasp-input",
  "parse_only": true,
  "analysis_batch": {"samples": [{
    "kind": "many_body_input", "id": "optical-setup", "path": "INCAR", "source_sha256": "<source-sha256>",
    "input_context": {"vasp_version": "6.4.3", "system": "slab"}
  }]}
}
```

Provide the explicit target VASP version and system type, and inspect the GW or BSE controls reported from INCAR. Add hash-bound evidence in `input_context.artifacts` for the relevant WAVECAR, WAVEDER and screened-kernel files. A single kernel file demonstrates availability only for that file. Check screening coverage for the full q mesh, especially for surfaces and molecules that require the full kernel. A digest match establishes the bytes alone. Check parent identity, basis, k-grid and spin before using the inputs. Restore missing inputs or correct the digest, and handle submitted runs through the project workflow.

When the XML contains several dielectric responses, select the exact comment, such as `density-density` or `current-current`. Supply a complete VASP `modeling` XML document. The parser honors reported tensor column names and accepts equivalent off-diagonal names of a symmetric tensor. Recover the original VASP document and column definitions after a document-root or tensor-column error.

```json mcp=sumo_band_dos_render case=static_electric_response
{
  "workdir": "/path/to/response",
  "parse_only": true,
  "analysis_batch": {"detail": true, "persistent_cache": true, "samples": [{
    "kind": "dfpt", "id": "static-response", "path": "vasprun.xml.gz", "source_sha256": "<source-sha256>"
  }]}
}
```

Use an XML from a static electric-response calculation. Effective `LEPSILON` identifies DFPT, and effective `LCALCEPS` identifies finite electric fields. Each dimensionless dielectric matrix retains its native XML key. The relaxed-ion sum combines compatible electronic and ionic terms from the final frame. Born tensors are in units of elementary charge and follow the XML atom sequence and Cartesian component order. The acoustic sum residual is the uncorrected tensor sum over atoms. `convergence_status` is `not_assessed`; tensor presence and a small acoustic sum residual do not establish SCF or ionic convergence. Restore the complete final response XML and its digest after truncation, invalid tensors or an atom-count mismatch. For a missing ionic term, check `IBRION` and whether the intended run included ionic response. [VASP LEPSILON](https://vasp.at/wiki/LEPSILON) · [VASP LCALCEPS](https://vasp.at/wiki/LCALCEPS)

```json mcp=sumo_band_dos_render case=piezoelectric_outcar
{
  "workdir": "/path/to/response",
  "parse_only": true,
  "analysis_batch": {"samples": [{
    "kind": "piezoelectric", "id": "piezo", "path": "OUTCAR.gz", "source_sha256": "<source-sha256>"
  }]}
}
```

Read the printed piezoelectric stress tensors in C/m². The field rows are Cartesian x, y, z and the stress columns are xx, yy, zz, xy, yz, zx. Ion-clamped and ionic terms retain their output headings. Recover a complete table with axis headers after truncation. VASP 5.4.4 and older require patch evidence before interpreting the sign. [VASP LCALCEPS](https://vasp.at/wiki/LCALCEPS)

```json mcp=sumo_band_dos_render case=boltzwann_tables
{
  "workdir": "/path/to/wannier",
  "parse_only": true,
  "analysis_batch": {"detail": true, "samples": [{
    "kind": "boltzwann", "id": "silicon", "path": "Si.wpout", "source_sha256": "<log-sha256>",
    "transport_tables": {
      "conductivity": {"id": "sigma", "path": "Si_elcond.dat", "source_sha256": "<conductivity-sha256>"},
      "seebeck": {"id": "seebeck", "path": "Si_seebeck.dat", "source_sha256": "<seebeck-sha256>"},
      "heat_current_coefficient": {"id": "k", "path": "Si_kappa.dat", "source_sha256": "<heat-current-sha256>"}
    },
    "transport_analysis": {
      "direction": [2, -1, 0],
      "temperature_window_k": [300, 400],
      "limit": 100,
      "encoding": "csv"
    }
  }]}
}
```

Read the tables produced by `postw90` with BoltzWann. Chemical potential is in eV on the native Wannier Hamiltonian reference, temperature is in kelvin, and the constant relaxation time comes from the log in fs. Carrier concentration requires a separate DOS, electron count and volume reference. The native K tensor contributes to open-circuit electronic thermal conductivity, which also requires the Seebeck and conductivity tensors. Keep the coordinate and axis arrays when handing off table values. Check `completion_reported`, `electrons_per_state_as_reported`, `interpolated_k_grid_as_reported` and `two_dimensional_nonperiodic_axis_as_reported` against the intended run. `periodicity_mode` distinguishes a printed 2D non-periodic axis from the documented 3D default assumption. For a 2D Seebeck calculation the non-periodic axis must be declared. `same_seed_names` checks filenames, and task receipts must establish run identity. A long output grid must retain the fixed printed-coordinate tolerance at every index. `convergence_status` remains `not_assessed`, and completion text or a reported k grid alone does not verify transport convergence. Recover the complete, same-run log and tables if the printed grids or requested digests disagree. With `persistent_cache=true`, changing one table reuses the other parsed tables and log. Summary mode omits coordinate and value arrays. [Wannier90 BoltzWann](https://wannier90.readthedocs.io/en/latest/user_guide/postw90/boltzwann/)

```json mcp=sumo_band_dos_render case=boltztrap2_native
{
  "workdir": "/path/to/transport",
  "parse_only": true,
  "analysis_batch": {"persistent_cache": true, "samples": [{
    "kind": "boltztrap2", "id": "silicon", "path": "Si.btj", "source_sha256": "<source-sha256>",
    "relaxation_time_fs": 10,
    "transport_analysis": {"direction": [1, 0, 0], "limit": 100, "encoding": "csv"}
  }]}
}
```

## 输运与批量描述符

Use a native BoltzTraP2 `.btj` from `btp2 integrate` with the uniform relaxation-time model. The reader uses the stored cell and converts the native Hartree energy axis to eV. Carrier concentrations use the difference from the native neutral electron count per cell divided by the reported cell volume. Supply `relaxation_time_fs` when a constant τ has an independent basis. If τ is missing, the as-stored σ/τ, κₑ/τ and Seebeck remain available and total ZT stays empty. BoltzTraP2 reports open-circuit electronic κₑ. For BoltzWann the open-circuit reduction uses the heat-current coefficient. Restore the complete `.btj` and update its digest for a truncated file. A table shape error leaves other tables and samples available. [BoltzTraP2 result format](https://gitlab.com/sousaw/BoltzTraP2/-/blob/public/BoltzTraP2/serialization.py) · [BoltzTraP2 Onsager coefficients](https://gitlab.com/sousaw/BoltzTraP2/-/blob/public/BoltzTraP2/bandlib.py)

Use `observation_page` to inspect a bounded page of feature observations. Optional `samples` and `features` narrow the page in batch and matrix order. Use the returned `next_offset` and `manifest_sha256` as `offset` and `expected_manifest_sha256` for continuation. If the manifest changes, restart at the first page after checking the paths and missing columns in `dataset_summary.recovery`. For a failed pair, `dataset_summary.pairs.recovery` locates its clean and adsorbed XML inputs. With `paired_groups=true`, the summary also lists eligible columns within each group. Missing values stay empty and carry their reason. Omit `observation_page` and set `detail=true` to retrieve the strict feature matrix for training.

```json mcp=sumo_band_dos_render case=observation_page
{
  "parse_only": true,
  "dos_batch": {"persistent_cache": true},
  "dataset": {
    "detail": false,
    "observation_page": {
      "features": ["dos.cell.total.unpolarized.states", "metal.bader_net"],
      "limit": 2
    }
  }
}
```

Add the usual work directory, samples, selections, energy windows and companion paths to these options. DOS accepts vasprun.xml and vasprun.xml.gz. Persistent caching reuses the selected curves when the integration window changes. Adding a selection scans the XML once and parses the ions for each newly requested selection. Restore a complete XML and update the digest after truncation or replacement. Adjusting a vacuum window reuses the reduction while the LOCPOT, structure and sampled coordinates match.

For up to 10,000 candidates, inspect one shard at a time. Supply an ordered `dos_batch.samples` array or a `dos_batch.sample_manifest` reference with `id`, `path`, and `source_sha256`. The local JSON manifest contains the same sample array and keeps the request small when paging. Use unique sample IDs, including when source basenames match. Pass the returned `next_index` and `layout_sha256` as the next shard index and expected layout digest. A page manifest binds the evidence within its own shard. Update a changed sample's digest and regenerate its shard. If a file fails, inspect `dataset_summary.recovery` for its source and missing columns. Retry the same index after recovery. Start with the current layout when candidates are added, withdrawn, or reordered. Use a separate full study with verified labels and material groups for training.

```json mcp=sumo_band_dos_render case=observation_shard
{
  "parse_only": true,
  "dos_batch": {"persistent_cache": true},
  "dataset": {
    "detail": false,
    "observation_page": {
      "shard": {"index": 0, "size": 32},
      "encoding": "json",
      "limit": 32
    }
  }
}
```

JSON pages return typed `records`, including numeric values and an explicit null for missing observations. CSV pages use the same column and row order with empty cells for missing values. Continue within a shard using the page offset and manifest before requesting the next shard. A changed layout requires starting over at the first shard.

Unchanged local manifests reuse their validated layout for the same shard size. If the manifest disappears during paging, restore the intended file, use its current SHA-256 and retry the shard. Reuse the previous layout digest only for the same ordered candidate IDs and paths.

Persistent reads reuse small observation cache entries while their file revisions are unchanged. If the local sample manifest changes during a shard evaluation, request that shard again with the current manifest digest to publish an observation page.

Use `dos_window_diagnostics` for the portions below and around the Fermi level inside each requested window. Vacuum-aligned samples can have different clipped integration limits, recorded for each side. Decimation sensitivity measures dependence on the tabulated knots. Test grid convergence with independent calculations at different resolutions.

Use one-based `pair.clean_to_adsorbed` in clean row order, excluding adsorbates. For site selections up to 512 substrate atoms, even without optional coordination analysis, check `mapping_analysis` for complete same-element alternatives that do not increase any atom's periodic displacement. Larger pairs remain readable with `not_checked_atom_limit`. If alternatives change site membership, `declared_mapping_delta` is conditional on the supplied row map; it is not a verified site change. Check trajectory evidence for actual exchanges rather than silently remapping rows. For Bader, an increase in basin electrons means a decrease in net charge at fixed valence. A PDOS integral in a shared E−E_F window compares projected states at each side's own Fermi level, not transferred electrons or causality.

For restructured slabs, set `pair.mapping_analysis` with an ambiguity tolerance and a neighbor cutoff in Å. The result reports alternative complete bijections within the declared displacement envelope, periodic coordination, elements and layer heights in each slab's native surface frame. If plausible mappings change the selected atom set, the affected site deltas have an explicit ambiguity reason. To recover a site-level comparison, verify the correspondence or select a complete invariant group of equivalent atoms.

```json mcp=sumo_band_dos_render case=pair_shifted_origin
{
  "parse_only": true,
  "dataset": {
    "detail": true,
    "files": {
      "1": {"directory": "sample-1", "pair": {"directory": "clean-1", "facet": "111", "site": "top", "clean_to_adsorbed": [1], "max_shift_angstrom": 0.5, "charge_tolerance_e": 0.01, "adsorbed_origin_shift_fractional": [-0.25, 0, 0]}}
    }
  }
}
```

Apply this option to the target sample's complete `pair` input when the cells use different origins in the same fractional basis. The vector is added to the adsorbed coordinates for substrate mapping. The declared one-based bijection, element checks and displacement bound still apply. Supply each grid and each surface cut in its own native coordinates. Changing the shift does not repair a displaced adsorbate or a grid in the wrong frame.

## 表面电势与电荷

### LOCPOT surface work functions

For a recovered slab, put its completed OUTCAR and [LOCPOT](https://vasp.at/wiki/index.php/LOCPOT) together. Use a potential suitable for [work functions](https://vasp.at/wiki/index.php/Computing_the_work_function), normally the ionic plus Hartree potential. Select the fractional lattice axis across the vacuum and non-overlapping windows on one or both sides. Example limits are illustrative, not automatic vacuum detection.

```json mcp=vasp_charge_post_check case=slab_work_function
{"server":"vasp","tool":"vasp_charge_post_check","arguments":{"workdir":"/path/to/slab","work_function":{"axis":"a","windows":{"lower":[0,0.25],"upper":[0.75,1]},"max_range_ev":0.05,"minimum_clearance_angstrom":0.5}}}
```

Read `distance_angstrom` and `planar_potential_ev` together. The distance follows the plane normal, not the tilted lattice vector. `origin_fraction` moves the periodic cut, not either input file. Use `native_fraction` to trace every point. For each side, `profile_slice_0based=[start,stop]` selects the returned profile rows from start up to but not including stop, even if the fractional window wraps across the original cell boundary. A side needs at least two planes outside the slab and a potential range within the supplied tolerance. Compare `sides.lower` and `sides.upper` separately. Their work functions subtract the final OUTCAR Fermi energy, not an electrode reference. If a side fails, inspect the profile instead of using the other side as a substitute. Check which OUTCAR lattice, positions and grid records were available. Flatness alone cannot establish vacuum, electronic alignment or a converged slab.

For two-channel LOCPOT choose `component` explicitly (`spin_up` or `spin_down`), and treat the result as channel-specific. Four-channel spinor potentials need separate interpretation. In a fixed-charge series use `locpot_component` and supply every point's own potential and fractional c-axis windows. Reusing one LOCPOT across charges does not establish independent vacuum levels. A supplied fallback is unused when native OUTCAR levels suffice unless explicitly selecting a spin channel.

定电荷序列用 LOCPOT 补读时，先按目标精度指定 `max_range_ev`。省略时仅按拟合区分相邻电位点的数值精度（1e−10 V，对单电子对应 1e−10 eV，加首尾浮点末位误差）判断数值相同（`numerically_constant`）。这不是文件打印精度声明或物理真空判据。显式容差优先，`explicit_range_passed` 仅说明通过该跨度检查。被拒窗口只保留 `window_mean_ev` 等原始统计，不把它作为该面的真空能。若所选面不合格，`fit_available=false`，按 `failed_point` 中的 OUTCAR、LOCPOT 路径和 `locpot_review.sides` 的窗口，用 `work_function`、`axis="c"` 复查。不要为通过检查而直接放宽容差。

### 同一固定电荷序列换电位标尺

先按表面、覆盖构型和计算方法分组。不要混用空位、不同吸附位点或不同晶胞。每个点保留 OUTCAR 摘要、可读的晶格与组成；这些信息相符也不能证明构型相同。正电荷表示移去电子。下例绝对零点和电荷仅为示范，请换成实际标定和记录。

```json mcp=vasp_charge_post_check case=fixed_charge_rhe
{"server":"vasp","tool":"vasp_charge_post_check","arguments":{"workdir":"/path/to/same-surface","fixed_charge_series":{"vacuum_side":"upper","points":[{"outcar":"OUTCAR.-1","charge_e":-1},{"outcar":"OUTCAR.0","charge_e":0},{"outcar":"OUTCAR.1","charge_e":1}],"reference_energy_ev":4.44,"reference_ref":"example:declared_absolute_SHE","reference_energy_scale":"SHE","electrode":"RHE","ph":7,"temperature_k":298.15,"target_potential_v":0.1}}}
```

`reference_energy_scale` 是输入绝对零点的标尺，`electrode` 是目标和输出的标尺。二者不同才按同一溶液条件换算：U_RHE = U_SHE + kT ln(10) pH/e。核对 `potential_shift_v` 和 `effective_reference_energy_ev`；省略输入标尺时沿用已给电极的绝对零点，**不再加 pH 项**。若要同时复核多个目标，把 `target_potential_v` 换成 `target_potentials_v` 数组，并指定 `energy_convention="vacuum_minus_fermi"`、`reference_uncertainty_v` 和 `target_tolerance_v`。超出实测区间不外推。换标尺不等于改变溶液或重新计算界面响应，插值电荷也不等于恒电位计算结果。

若标尺条件缺失或不同点的参数冲突导致拟合受阻，查 `point_readbacks` 中各点的 OUTCAR 路径与哈希、费米能、所选面功函数及 `observed_settings`，另查 `unreadable_points`。这些观测不共享已验证的电位轴。不同吸附构型各自建立序列，在相同电极零点、溶液条件与取面约定下分别定位目标电位。两条曲线的试算电荷之差不是吸附能差；不能把定电荷插值当作恒电位能量或自由能。

### Density cross-check and data sets

For an asymmetric slab inspect each entry in `dataset.sources[].platforms` and vary the declared windows when several plateau candidates are plausible. Check `side_clearance_angstrom`, `span_ev` and `dipole_correction` against the actual c-oriented slab. A thin, overlapping or nonflat window excludes its side from work functions and projected-band alignment. Applied dipole corrections require `IDIPOL=3` for this orientation. Local site potentials have their own values relative to that run's Fermi level.

Check each plateau's `potential_definition`. VASP's effective `LVHAR` and `LVTOT` select different written quantities. Contradictory effective flags block the observation. A pair with one known potential definition and one unknown definition leaves its potential comparisons empty. [VASP LVHAR](https://vasp.at/wiki/LVHAR)

```json mcp=sumo_band_dos_render case=charge_checked_vacuum
{
  "parse_only": true,
  "dataset": {"components": ["locpot"], "vacuum_density_limit_e_per_angstrom3": 0.0001, "detail": true}
}
```

Add the slab windows, surface orientation, samples and companion directories. The optional density limit checks the peak absolute planar electron density in each window against the matching CHGCAR. Both files must have the same ordered structure and grid. A failed density check affects that vacuum reference while local site potentials retain their own checks. Use the source digest in `density_check` to trace the assessment. Restore a missing or damaged CHGCAR, or choose a further field-free window when the charge tail is too large. This mirrors the physical checks used by VASP in `LVACPOTAV` without reproducing its automatic plateau search. [VASP LVACPOTAV](https://vasp.at/wiki/LVACPOTAV)

Use the native grid observation for a plane at a specified fractional coordinate on a tilted or orthogonal cell. The returned Cartesian normal points in the direction of increasing fractional coordinate. The plane axes follow lattice order. Charge planes are in e/Å³ with their cell integral in electrons. LOCPOT is in eV and ELF is dimensionless. For collinear CHGCAR, `diff` is magnetization density. For a four-block CHGCAR, use `diff_x`, `diff_y` or `diff_z` and check the original spin frame before interpreting direction.

```json mcp=critic2_run_and_parse case=grid_slice
{
  "parse_only": true,
  "observation": {"axis": "a", "slice_index_0based": 1, "component": "total", "persistent_cache": true}
}
```

Supply `workdir` and the grid's `observation.source`. Slices use native samples and are capped at 65,536 points. Omit the slice index for planar averages alone. The reader checks all component blocks before returning. Use the same evidence root to reuse the reduction across processes. A scalar LOCPOT reduction along `c` also supports changes to the vacuum window and Fermi energy without rereading its voxels. If truncation or component shape mismatch blocks the read, recover a complete grid and verify its new digest.

Native SOC CHGCAR can include real and imaginary PAW augmentation and a numeric trailer between mesh blocks. The grid reader validates that layout and reports the selected signed mesh, excluding the augmentation records and trailer from the voxel integral.

```json mcp=critic2_run_and_parse case=grid_components
{
  "workdir": "/path/to/slab",
  "parse_only": true,
  "observation": {
    "source": {"id": "density", "path": "CHGCAR.gz", "source_sha256": "<source-sha256>"},
    "axis": "b",
    "slice_index_0based": 1,
    "persistent_cache": true,
    "components": ["total", "diff"]
  }
}
```

Request components together to compute the same plane and profile in a single grid pass. `component_results` carries a density in e/Å³ and integral in electrons for `total`, or a signed density in μB/Å³ and integral in μB for native magnetization. The older scalar `integral_e` alias for signed magnetization carries the same value as `integral_mu_b`. For SOC, select the reported `diff_x`, `diff_y` and `diff_z` meshes and establish the spin frame separately. An absent component has an explicit reason while the available profiles are retained. A damaged gzip invalidates the pass. Recover the complete file with its current digest. Repeat the same selection in any order to reuse the verified reductions.

With `chgdiff` and `charge_dipole`, provide an explicit surface orientation, charge neutrality tolerance in electrons, and maximum planar charge density at the slab cut in e/Å³. Read the signed first moment along the oriented slab normal in e·Å. Its sign uses physical charge, the negative of the VASP electron population difference. A missing grid, charged difference or cut through appreciable charge leaves the dipole unavailable. Check the selected branch before comparing different slab orientations.

```json mcp=sumo_band_dos_render case=charge_dipole
{
  "parse_only": true,
  "dataset": {
    "components": ["chgdiff"],
    "charge_dipole": {
      "cut_density_max_e_per_angstrom3": 0.00001,
      "side_split_fraction": 0.5
    },
    "neutrality_tolerance_e": 0.00001,
    "surface": {"origin_c": 0.75, "axis_sign": 1, "clearance_angstrom": 0.1},
    "detail": true
  }
}
```

The split divides the unwrapped fractional coordinate into lower and upper regions. Both side dipoles use the same cut as origin so they sum to the total. Individual side charges can be nonzero, making individual side moments origin-dependent. Compare only equivalent cuts and splits. Select a cut for which the mapped substrate occupies one consistent periodic copy. A half with no native grid planes returns a missing side value.

Side charge and side dipole differences require the same fractional origin after periodic registration. Re-express a shifted cut in the registered frame before retrying. The total neutral dipole retains its own branch and vacuum checks.

With `dos_batch.persistent_cache`, changes to the neutrality threshold, slab cut or side split can reuse the exact-grid reduction when file digests, selected sites and required planar data agree. A changed or damaged grid is checked for the affected sample and combination. Correct the source file and repeat the request to recover.

```json mcp=sumo_band_dos_render case=fragment_electron_balance
{
  "parse_only": true,
  "dataset": {"components": ["chgdiff"], "density_source_tolerance_e": 0.001, "detail": true}
}
```

## 电荷差分与成键

三份 VASP CHGCAR 已回收时，按复合物、冻结基底和冻结吸附物选文件。先确认相同晶格、原点、势与方法，片段位置不单独弛豫。文件必须是同一坐标系，程序不会平移体数据或插值调整网格。示例选 a 方向，即平行 b、c 的面。省略 `axis` 仍按 c。仅看曲线时省略 `volume_output`。

```json mcp=vasp_charge_post_check case=planar_electron_transfer
{"server":"vasp","tool":"vasp_charge_post_check","arguments":{"workdir":"/path/to/collected-charge","charge_difference":{"system":"system/CHGCAR","slab":"slab/CHGCAR","adsorbate":"adsorbate/CHGCAR","axis":"a","volume_output":"CHGDIFF"}}}
```

- `sources` 给出各文件摘要、组分数与总密度积分（电子数），请对照每份 SCF 的 NELECT。相减顺序是复合物减两份片段，正号表示电子增加，不强制总差为零。磁化块、增强占据不计入总电子密度。各份 INCAR 在对应目录时可用 `verify_reference_inputs` 补查 ENCUT 和偶极设置。
- 画曲线用 `distance_angstrom` 与 `delta_density_e_per_angstrom3`。截面累计量 `cumulative_delta_electrons_e` 按 `cut_distance_angstrom` 积分半开区间 [0,cut)，已经计入截面积。起点是原生网格零点，末点含完整晶胞，不是原子电荷。
- `volume_output` 只写新文件。指定 CHGDIFF 或 CHGDIFF.gz 时，把 `field_source` 原样传给下游 `critic2_run_and_parse` 的 `observation.source`，使用同一 `workdir` 和 `parse_only=true` 复查切片。差分场不能替代 CHGCAR 续算。


Supply the combined CHGCAR and the atom-mapped `density_parts`. Set each fragment's `expected_electrons` from its SCF output. The check compares the combined grid integral to XML `NELECT` and each fragment to its declared electron count before interpreting the residual. Opposite fragment errors can otherwise cancel. Restore the matching native files or correct a misdeclared count and retry. The declared fragment counts remain separate from derivation or task identity evidence.

```json mcp=sumo_band_dos_render case=collinear_spin_density
{
  "parse_only": true,
  "dataset": {"components": ["chgdiff", "spin_chgdiff"], "grid_profiles": true, "detail": true}
}
```

For collinear spin-polarized runs, request `spin_chgdiff` to subtract the native up-minus-down meshes separately from the charge meshes. Use matching grids and the same spin convention for the combined calculation and every frozen fragment. The local signed magnetization density is in μB/Å³ and its integral is in μB. This integral can be nonzero even when the charge difference is neutral. A paired change needs matching signs in the mapped OUTCAR moments. Recover a missing magnetization block by supplying the matching spin-polarized output. Use the separate native grid observation for SOC vector components.

For an unlabelled candidate, export a separate pair using the training method and descriptor definitions. Read its nonmissing deltas in `training_handoff.recipe.request_order`. Use that vector with the existing `feature_explanation_v1` candidate input and pin the trained artifact digest. Keep the candidate XML and companion digests with the paired CSV.

For a qualified training handoff, use `source_readback` with the sample ID and feature source digest from the fitted row. It identifies the clean, adsorbed and isolated XML references, companion directories and digests, and the energy terms in eV used to reconstruct the label. The feature digest binds the ordered columns, exact definitions, sample energy zeros, source values and pair method. The `recipe_sha256` identifies the shared feature definitions used by the training interface. `holdout_group` records the field and value for each sample. Reusing the same clean or adsorbed XML bytes in different holdout groups blocks training. A common isolated adsorbate reference is allowed. Resolve a slab-source conflict by correcting the groups or recovering the correct slab sources. Label energy terms stay outside the feature vector.

Use `bond_labels` in the sample and its clean pair to compare sets of periodic bonds. The reported mean and population standard deviation require each member to pass that column's checks. Match endpoints, periodic images and orbital bases through the atom map. Observation exports carry the actual spin, the union of member atoms and the list of translations in bond-label order. A sign or integral conflict in one spin marks the corresponding statistic unavailable. Restore the matching LOBSTER output and retry.

```json mcp=sumo_band_dos_render case=bond_window
{
  "parse_only": true,
  "dataset": {
    "detail": true,
    "components": ["cohp", "coop"],
    "bond_window_ev": [-0.5, 0.5],
    "integral_tolerance": 0.001
  }
}
```

Add each sample's bond label and companion directory. The window uses the LOBSTER Fermi reference in eV. Compare the raw integral with the tabulated cumulative integral, using the native raw curve between tabulated energies. A failed ICOHP or ICOOP comparison leaves its column empty and keeps independently valid energy-window and other spin results. Persistent caching reuses verified curves across window changes and reevaluates quality from a changed log without reopening the curve or integrated list. Inspect `endpoint_basis` and the reported spilling before interpreting the projections. Paired training requires reported basis evidence for the endpoint elements. [LOBSTER projection method](https://doi.org/10.1002/jcc.24300)

Projection quality records distinguish total from charge spilling. Supply one total spilling value per spin in the matching `lobsterout`. The optional maximum applies to total spilling. When a Bader valence list is absent, invalid, or conflicts with the atom-type valences recorded in `vasprun.xml`, the net-charge column records the reason and the independently checked basin population remains available. Supply the actual atom-ordered valences for the matching PAW datasets to recover a net charge. Without the XML atom-type metadata, the supplied valences remain unverified.

With a DDEC charge-balance tolerance, complete XML atom-type valences and `NELECT` give the expected net cell charge. The expected charge equals the sum of neutral valences minus `NELECT`. Inspect `ddec_reference` before comparing with a neutral system. If a declared reference conflicts, recover the matching SCF and DDEC records and correct the expected charge.

The curve header and integrated list must agree on the ordered species and atom indices. Legacy list entries with a bond multiplicity above one aggregate several bonds and leave their periodic images unknown. Use an image-resolved output to compare individual bonds, and never substitute a divided legacy average for a measured image.

```json mcp=lobster_run_and_parse case=compressed_bond
{"workdir": "/path/to/lobster-run", "parse_only": true, "cohp_label": "1"}
```

Set `workdir` to the local directory with the LOBSTER log, curve and integrated list. Read-only parsing and the dataset accept gzip companions when the respective plain files are absent. Each source digest identifies the stored bytes. Check `quality_issues` for conflicting spin counts or a log that says the selected population was skipped. Verify that the files came from the same run before applying the observed ICOHP to a dataset. A corrupt or truncated file, declared grid size mismatch or conflicting population type leaves the affected observation unavailable. A nonfinite integrated-list value leaves that spin's ICOHP or ICOOP empty and preserves valid curve-derived values. Restore the complete companion and retry with its current digest.

Each entry of `paired_changes.groups` contains one method, reference and set of available features. Use its `recipe_sha256`, `samples`, `materials` and CSV SHA-256 to track the export. The CSV header carries both XML digests and the feature columns, with units and reference windows in the recipe. Groups are descriptive, including single-material groups and records with incomplete companion evidence. Use `paired_changes.training_handoff` only after its blockers clear and the selected features have independent material groups. Work functions, local potentials and vacuum-referenced DOS require matching reported potential definitions across all training samples. Total DOS may remain usable when PDOS or volumetric files are absent. Keep missing values empty. Recover the matching source for a missing projection, damaged gzip, incompatible reference or stale digest, then rerun and recheck the affected features and group digest.

An explicitly selected site can retain Bader, DDEC or other companion values when the XML has no PDOS for its orbitals. Structure verification can still match the atom indices against the supplied POSCAR or CONTCAR. Each companion still has to pass its own identity checks. Keep the PDOS feature empty and inspect `site_issues` if geometry cannot resolve the requested site.
