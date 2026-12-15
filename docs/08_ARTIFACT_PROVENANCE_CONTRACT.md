# 产物、来源和复用

## 日常项目

1. 用项目、任务、计算尝试与目标目录确定结果来源。区分输入、原始输出、转换文件和分析结果。保留原始文件。
2. 收集时核对目标、文件集合、大小和 SHA-256。重复分析优先复用随本次计算保存且核验通过的收集清单。来源变更、文件缺失或摘要不符时检查具体差异，重新收集使用新目录。
3. 本地导入可证明导入时看到的文件内容。远程来源另需对应作业和收集记录。已有文件、文件名或一次成功解析都不能独立证明来源。
4. 分析记录所选计算段、输入版本、解析器与单位。图形文档保留数据和样式，编辑现有文件核对 `base_sha256`。执行证据放在仓库外。

相关实现见[回收](../tools/mcp/mcp_project_collection.py)、[解析](../tools/mcp/mcp_project_analysis.py)。结构化契约见[文件回执](../schemas/artifact_receipt.schema.json)、[来源图](../schemas/provenance_graph.schema.json)。

## 受控研究的证据模型

## Provenance events

Every state transition emits a `ProvenanceEvent`.

Event types include:

```text
task.created
task.validated
inputs.materialized
compute.authorized
compute.submitted
compute.started
compute.observed
compute.completed
compute.failed
artifact.registered
parser.executed
analysis.executed
gate.evaluated
claim.created
claim.reviewed
knowledge.updated
```

## Lineage

Lineage must answer:

- What input produced this output?
- Which code version produced it?
- Which method profile was used?
- Which runner and environment were used?
- Which gates passed or failed?
- Which claims depend on it?

## Evidence packets

A released scientific claim must have an evidence packet containing:

- claim text
- claim release state
- claim release policy decision
- source artifact IDs
- parsed result IDs
- gate results
- evidence level and claim eligibility for every evidence record
- method profile
- scientific rule kernel and reference state
- limitations
- citations or source records
- review decision
