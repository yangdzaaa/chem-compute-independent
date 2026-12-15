# Periodic DFT execution and assessment

以下为 ChemExpert-73 的方法与适配示例。仅按任务选用科学检查项。`repo:` 指上游版本的资料位置。工具名、资源示例、默认值和界面均须核对当前实现。执行遵循[本项目技能](../SKILL.md)，不能根据示例发起操作或更改授权。

Follow [shared scientific execution](../../chem-real-compute-orchestration/SKILL.md). Use Runtime, SDK, CLI or MCP according to the available host; do not create another execution flow in this Skill. Discover installed engine and operation schemas rather than treating this guide as a backend availability table.

Use [VASP Brain](../../vasp-calculation-brain/SKILL.md) for scientific planning and evidence-based diagnosis. For candidate prescreening, modeling, VASPKIT location, NEB checks and monitoring details read [scientific-operations.md](scientific-operations.md). Those existing scientific checks remain applicable.

For VASP/QE/CP2K workflows, retain exact code/build/backend, functional, PAW/pseudopotential and basis/cutoff identities, k mesh, spin/charge, symmetry and corrections. Converge the requested observable. A named module or executable probe is not execution or scientific validation. Never substitute one engine's tags or units for another's.

CP2K `ENERGY_FORCE` runs as a shared `single_point` task with one fixed geometry. Verify normal termination, SCF convergence, ordered forces, and hashes for the input, basis, potential and output. When labeling a committee candidate, keep its source index and exact cell and positions through the training export. See `repo:docs/mace-dynamics.md`.

## VASP fixed-cell AIMD

Use `vasp_aimd_prepare` on an analyzed static parent with verified remote PAW_PBE. Bind the returned POTCAR hash and mapping in the new `aimd` task. State seed, temperature, steps, timestep and collision probability. Read [record alignment](vasp-aimd/association.md) and the [CO check](vasp-aimd/verification.md). Preserve REPORT, XDATCAR and the complete CONTCAR. Do not assign force labels to XML finalpos or restart from geometry alone. See `repo:docs/vasp-aimd.md`.

For a completed MD parent use `vasp_aimd_resume_prepare` with its current analysis ID and additional steps. Follow [continuation checks](vasp-aimd/continuation.md). Keep the exact CONTCAR, final REPORT random state, ensemble, timestep and PAW. Check the first predicted position and velocity against XML. Do not infer the same stochastic path from matching counters.

## Quantum ESPRESSO fixed-cell AIMD

Use `qe_aimd_prepare` with the collected SCF parent, current analysis ID, explicit NVE steps, timestep in fs and initial temperature in K. Verify parent job identity, input/output and UPF hashes. Start a new CPU task with family `aimd`. Zero temperature starts at rest. Positive temperature uses PW initialization without a reproducible seed. Use the [PW time and force guide](qe-aimd/clock.md) to associate each electronic calculation with the right kinetic energy. Exclude terminal positions from labels and check the [hydrogen timestep comparison](qe-aimd/verification.md) before interpreting energy statistics. See `repo:docs/qe-aimd.md`.

For a completed PW 7.0 NVE segment use `qe_aimd_resume_prepare` with its task ID, current analysis ID and additional steps. Require the collected native `pw-verlet.dat` and the terminal geometry. Keep the original timestep, UPFs and trajectory group. Recompute electrons and verify each displacement, kinetic energy and absolute iteration against [PW ionic continuation](qe-aimd/continuation.md). Reject a missing history or reinitialized velocity.

## CP2K Born–Oppenheimer AIMD

Use the shared CP2K `aimd` task family for fresh fixed-cell NVE with a declared step count, timestep in fs, initial temperature in K and seed. Use element-named KINDs with CP2K 8.2 XYZ output. Bind the basis and potential files to the prepared task. Collect stdout, position and force XYZ files and the `.ener` history before analysis.

Check the initial frame and every requested step, SCF convergence, ordered atoms and force identity. Cross-check `.ener` time and potential energy against each frame before using temperature, kinetic energy or the conserved-energy trace. Assess timestep and SCF sensitivity and production sampling separately from the engineering checks. See `repo:docs/native-workflows.md`.

## Charge-analysis lifecycle

For native remote VASP, prepare a project directory with POSCAR, INCAR and KPOINTS. Explicitly set `generate_remote_potcar=true` and `potential_family=PBE`. The remote host must have licensed PAW_PBE resources and VASPKIT 103. Preparation binds the generation policy and POSCAR hash. Submission verifies the generated sequence, optional `potential_mapping`, optional `expected_potcar_sha256`, and actual file hashes before Slurm dispatch. Collection rechecks the remote hash. Keep POTCAR on site. Only carry verified identities, titles and ZVAL into analysis. A pending recipe does not establish generation.

Bind the accepted parent geometry and input identities. The internalized teacher-validated Bader reference profile preserves `LVHAR=True`, `LCHARG=True`, `LAECHG=True`, `NSW=1`; do not silently substitute a different static recipe. Check inherited IBRION/ICHARG/ISTART against actual restart files. Verify which ionic geometry generated each density.

Use the desktop charge dialog or `chem_compute_ops.scientific_workflow.start_scientific_workflow(client, project_id, "bader", parameters)` for the Slurm sequence. Configure separate server-side `defaults.engine_commands.vasp` and `defaults.engine_commands.bader` and two fresh workdirs. Select parent atom IDs, then bind the reference INCAR/POSCAR to the parent recipe and reuse its KPOINTS and POTCAR hash. Check the full CHGCAR against the reference NELECT within 0.01 e before the single-process Bader task. Compare the collected ACF against that CHGCAR and the solver version. For an interruption, inspect recorded tasks and scheduler identity first. A fresh workflow ID with an analyzed `reference_task_id` can reuse a verified reference. Never resubmit an uncertain job. Reopen the workflow by its original ID after detaching. Keep the same Runtime project, evidence root, MPI and library settings across restarts. The original synchronous SDK helper remains foreground-only.

The shared `bader_reference_density` operation accepts an analyzed reference task and parent task ID, or three explicit density paths, plus a new output path. Its streaming path uses pymatgen structure semantics, ASE minimum-image geometry and bounded NumPy float64 chunks. It checks cell/grid/atom order, integrates every total-density point, streams source/output hashes and publishes through disk-backed protected streams. The legacy bytes helper still uses full arrays. Non-MD reference input omits inert inherited velocity blocks while preserving fixed atoms. See `repo:docs/bader-analysis-workflow.md` for the full sequence and remaining limits.

For request examples, group CSV and current size/automation limits, read `repo:docs/bader-analysis-workflow.md`.

When reanalyzing a collected Bader task through `bader_populations`, provide the VASP reference task and `parameters.bader_task_id`. Inspect `valence_reference.reference_density` for the three VASP source hashes, the two sealed solver input hashes and full grid count. The shared reader replays AECCAR0 + AECCAR2 and checks the actual CHGCAR and CHGCAR_sum files. A standalone ACF with matching total charge has weaker provenance.

For three-system charge difference use frozen fragments from the same accepted geometry, identical cell/grid and compatible theoretical method and potentials. Keep fragment charge/spin as independent electronic states. Establish self-consistent density and reliable solvation identity; missing evidence remains unknown. Verify each density integral and final residual against total minus fragment NELECT, not an unconditional zero. Integrate the complete grid; display downsampling is never quantitative evidence.

When associating OUTCAR convergence with a vasprun.xml ionic record, match the free energy printed after the terminal electronic-cycle marker. VASP stress asymmetry at or below 1e-6 kbar is averaged with its recorded tolerance and observed asymmetry. Larger asymmetry leaves the stress unavailable for that frame.

`charge_difference` now streams the complete grids and can publish a persistent CHGDIFF field with `field_output_path`. The common VTK field panel displays signed surfaces and slices; full-density reductions use a disk-backed NumPy cache independently of the display sample. CUBE export converts e/angstrom^3 to e/bohr^3 and records the source hash. See `repo:docs/charge-difference-fields.md`. Numerical roundtrips and a real recovered total density are different evidence from three actual self-consistent fragment calculations; report which were executed.

Run and collect through the shared task lifecycle. Inspect final electronic/ionic convergence, active force norms and structure identity; reaching NSW or a normal scheduler exit is not relaxation convergence. Preserve exact failed attempts, continuation parents and job ownership. POTCAR is licensed input, not a redistributable analysis artifact.
