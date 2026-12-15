# 引擎插件与项目适配

[插件清单](../schemas/plugin_manifest.schema.json)描述注册信息。项目适配器按操作支持输入、资源检查、脚本、输出清单、进度和解析。插件注册、项目入口支持和实际软件可用性需分别核对。

- [VASP](usage/DAILY_VASP_PROJECT_WORKFLOW.md) 关注结构、INCAR、KPOINTS、赝势来源和阶段间输入身份。
- [Gaussian](MCP_DAILY_USE.md#从分子直接准备-gaussian-输入) 关注电荷、自旋、路线、检查点和计算段。续算保留原始来源。
- [ORCA](MCP_DAILY_USE.md#orca) 由[项目适配器](../packages/chem_compute_orca/src/chem_compute_orca/project_engine.py)检查单个输入、依赖和资源。解析与 [HESS 读取](../packages/chem_compute_orca/src/chem_compute_orca/hess_reader.py)各有独立测试。
- [MD](MCP_DAILY_USE.md#从科研问题推进已准备的-md-输入) 关注输入依赖、轨迹、拓扑、单位和采样窗口。
- [ML](../packages/chem_compute_ml/) 要区分模型登记、评分、短弛豫、训练准备与实际训练。权重身份、环境和适用元素影响结果可比性。

## 受控工作流的输入要求

### Shared final input approval v1

`chem_compute_core.final_input_approval.v1` is the only contract that may state
that a VASP, Gaussian, MD, or ML input candidate has a complete structure-evidence
package. Engine packages may render and inspect no-side-effect previews, but they
must consume this core decision before any final-input materialization or runner
preflight can pass.

The request binds one engine, the input-candidate ref, and a canonical content
SHA-256 to all of the following:

- canonical structure or molecule and coordinate refs
- conversion receipt and unit transformation refs
- topology descriptor and topology review refs
- condition, reference-state, and consistency-check refs
- versioned method-profile ref, declared engine family, and canonical SHA-256 evidence
- calibrated reference-state evidence
- `ResearchDecisionPackage`, `MethodDecision`, `ModelingDecision`, and
  `ParameterDecisionSet` refs
- passing `core.structure.topology.v1`, `core.structure.units.v1`,
  `core.structure.reference_state.v1`, and
  `core.structure.method_profile.v1` results

The decision embeds and reconstructs the complete request, derives a deterministic
approval ID, and remains `P0` with execution, materialization, runner dispatch,
scientific success, claim release, and capability promotion set to false. VASP and
Gaussian submit preflights accept the complete decision rather than a caller-made
`final_input_approval` reference. MD and ML expose the same core-consumption gate at
their input-preview boundaries. Each adapter reconstructs the candidate and
recomputes its content SHA-256, so reusing the same candidate ID after changing its
content fails closed. Candidate ref/content, engine, method-profile engine,
decision, or evidence mismatches also fail closed.

Candidate DTOs must preserve the canonical-object, coordinate-set, method-profile,
and method-decision bindings used to produce them. The MD candidate digest covers
the ordered system-preview plus protocol-preview pair; the ML candidate preserves
the complete frozen `DatasetSnapshot`, including content and source hashes. The
method-profile gate emits the engine family from the reconstructed `MethodProfile`,
so a caller cannot relabel Gaussian method evidence as VASP, MD, or ML evidence.

This candidate-level decision is not a digest of later materialized files. VASP
POSCAR/INCAR/KPOINTS/POTCAR materialization and Gaussian GJF byte equality remain
separate downstream gates under `PROM-T0029` and `PROM-T0033`.
