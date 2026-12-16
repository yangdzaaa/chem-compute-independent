# 外部参考与实践案例

按[科研经验调研与复用](23_OPEN_SOURCE_REUSE_POLICY.md)选择能回答当前问题的资料。以下是检索起点，可补充研究组脚本、论文附录、真实故障和相应修复。链接可能指向滚动版本，作决定时核对实际安装版本及原始条目。

## 从实践到验证

| 问题 | 可借鉴的做法 | 在 Chem Compute 中怎样核实 |
| --- | --- | --- |
| 离子步结束能否判为收敛？ | [VASP EDIFFG 手册修订 32794](https://vasp.at/wiki/index.php?title=EDIFFG&oldid=32794)区分正值的能量变化、负值的力和零值的步数上限，分子动力学不适用 | [监控回归](../packages/chem_compute_vasp/tests/test_monitor_convergence.py)核对相邻完整离子步、约束与任务类型。达到步数上限不能证明已满足能量或力判据 |
| 提交后本地写入失败，能否重试？ | [AiiDA 进程与执行记录](https://aiida.readthedocs.io/projects/aiida-core/en/stable/topics/processes/concepts.html)区分执行定义和实际发生的事件 | [调度回执回归](../packages/chem_compute_core/tests/test_project_scheduler_receipts.py)在模拟接收后注入持久化失败，核对恢复能找到同一作业且不会重复提交 |
| 识别报错能否自动改参数？ | [Custodian 错误处理](https://materialsproject.github.io/custodian/custodian.custodian.html)将检测与纠正分开 | [只读诊断](../packages/chem_compute_vasp/src/chem_compute_vasp/custodian_vasp_signatures.py)仅采用部分特征，核对[监控回归](../packages/chem_compute_core/tests/test_project_mcp_remote.py)的告警和致命标记。恢复另核对证据与授权 |
| 日志能读完，数值就对吗？ | [cclib 回归测试](https://cclib.github.io/development.html)区分解析文件和明确断言属性 | [扫描回归](../packages/chem_compute_gaussian/tests/test_family_evidence.py)用构造日志核对 13 个点、偏置、绝对能量和缺收敛反例。该例检验本项目解析器 |
| 可否跳过重复的轨迹处理？ | [MDAnalysis 按帧变换](https://userguide.mdanalysis.org/trajectories/transformations.html)在读取时变换当前帧 | 复用时核对拓扑、变换顺序和周期条件，比较跨段抽帧与顺序全读 |
| 续算文件能否跨机器复用？ | [OpenMM 检查点](https://docs.openmm.org/latest/api-python/generated/openmm.app.checkpointreporter.CheckpointReporter.html)依赖体系和运行平台 | 核对版本、硬件与状态保存范围，区分可恢复状态、统计可比和逐帧一致 |

[Stodden 与 Miguez 的计算研究复现实践](https://openresearchsoftware.metajnl.com/articles/10.5334/jors.ay)建议在研究过程中追踪工作流。对 Chem Compute，优先从已有任务回执、原始输入输出和测试保留可核查依据，减少事后人工重建。

## Codex

- OpenAI Codex AGENTS.md guide: repository-level instructions and directory-level guidance.
- OpenAI Codex best practices: validation, agent workflow, and repo guidance.
- OpenAI Codex subagents: parallel exploration and specialized subagents.

## Python tooling

- Astral uv workspace documentation: multi-package monorepo with one lockfile and isolated package dependencies.
- Typer documentation: type-hint-based CLI.
- Pydantic documentation: runtime validation and serialized data contracts.

## Data platform

- PostgreSQL current documentation: authoritative relational source of truth and full text capabilities.
- MinIO AIStor documentation: S3-compatible object store deployment profile.
- Qdrant documentation: vector search and hybrid retrieval.
- NATS JetStream documentation: durable message persistence and replay.
- Redis documentation: cache, locks, rate limits, and short-lived coordination.

## Scientific workflow references

- [jobflow](https://materialsproject.github.io/jobflow/jobflow.core.html) for job composition and dependencies.
- [ASE](https://docs.ase-lib.org/ase/atoms.html) for atomic structures and calculator interfaces.

## Open-source reuse and license compliance

- Open Source Initiative license list and Open Source Definition: license status and rights baseline.
- GitHub Choose a License guidance: practical license comparison and obligations.
- SPDX license identifiers and license text references when recording dependencies.

## Other scientific references by task

- pymatgen: materials data structures, transformations, VASP input/output.
- cclib: quantum chemistry log parsing.
- MDAnalysis and MDTraj: trajectory handling and analysis.
- RDKit: cheminformatics, molecular fingerprints, conformer generation.
- OpenMM, GROMACS, and LAMMPS Python tooling: MD execution and analysis integration.
- scikit-learn, PyTorch, Optuna, BoTorch, MLflow concepts: ML and active-learning workflows.
- Crossref, OpenAlex, Semantic Scholar, and CSL tooling: literature metadata, citation, and knowledge ingestion.

## Provider and secret registry references

- The Twelve-Factor App config principle: environment-specific configuration belongs outside code and should be supplied through the environment.
- OpenAPI security scheme concepts: provider authentication schemes should be explicit, such as API key, bearer token, OAuth2, basic auth, SSH key, or none.
- Backstage software catalog concepts: source/provider registries should describe ownership, capabilities, lifecycle, and integration boundaries.
- HashiCorp Vault concepts: future secret-manager adapters should reference secrets without exposing values and should support rotation.
