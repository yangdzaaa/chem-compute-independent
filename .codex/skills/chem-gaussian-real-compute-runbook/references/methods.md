# Molecular quantum calculations

以下为 ChemExpert-73 的方法与适配示例。仅按任务选用科学检查项。`repo:` 指上游版本的资料位置。工具名、资源示例、默认值和界面均须核对当前实现。执行遵循[本项目技能](../SKILL.md)，不能根据示例发起操作或更改授权。

Use [shared scientific execution](../../chem-real-compute-orchestration/SKILL.md); available molecular engines and their actual schemas come from the running program. Gaussian, ORCA, xTB and other target engines do not share input syntax or checkpoint semantics. A registration or planned integration is not proof of an executable backend.

Check molecular identity/conformer, charge and multiplicity, method, basis/ECP, relativistic and solvent treatment, job type and resource limits. Record atom ordering, geometry source and checkpoint lineage. Scientific parameter explanations support reproducibility and diagnosis; do not invent a manual scientific approval chain.

Read [scientific-checks.md](scientific-checks.md) for preserved job-family parameters, bounded monitoring and recovery guidance. Separate normal termination, optimization convergence, wavefunction stability, frequency/TS characterization and physical assessment. A single imaginary mode is not sufficient to identify a transition state without mode/endpoint evidence. Preserve original checkpoints and do not change method, charge or multiplicity as an unexplained repair.

Use local filesystem paths for local files and POSIX paths for remote work/scratch. Verify scheduler resources against Link0 or MPI/OpenMP settings. Recover into a new task-owned directory, stage only required inputs and bind returned outputs before parsing. Do not replace a full regression suite with one successful real job.

For local gas-phase Gaussian or ORCA optimization and harmonic frequencies, use `molecular_sequence` with one project XYZ, its SHA-256 and an explicit charge, multiplicity, method, basis and resources. See `repo:docs/molecular-sequence.md`. Verify each task's identity and complete ordered geometry. Read [mode counts and signs](molecular-sequence/modes.md) and [thermal terms](molecular-sequence/thermal.md). Nonpositive modes block automatic def2-TZVP follow-up. Keep the frequency job's Gibbs energy separate from the new single-point electronic energy.

Explicit `stationary_point=transition_state` requests an initial Hessian and a saddle search followed by independent harmonic frequencies. Require one imaginary mode and all other modes positive. To inspect its endpoints, use `molecular_mode_prepare`, optimize both displaced XYZs as minima, compare their structures and validate the reaction coordinate. Distinguish these checks from IRC. Use `microkinetics_molecular_run` for matched gas-phase paths. See `repo:docs/microkinetics.md`.
