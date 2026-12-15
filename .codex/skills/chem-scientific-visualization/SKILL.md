---
name: chem-scientific-visualization
description: Create and export publication figures, structure-linked plots and scientific field views in Chem Compute with physical units and shared presets.
---

# Scientific visualization

按需查[实测案例](references/knowledge-protocol.md)或[历史审阅笔记](references/cases.md)。在[项目知识库](../chem-knowledge/SKILL.md)目录用 `python3 -B guide.py --skill chem-scientific-visualization`定位题号，按记录和版本复核。历史案例不代表当前计算。

实际计算、读取任务和回收均遵循[项目 MCP 流程](../chem-real-compute-orchestration/SKILL.md)。下文及参考中的外部版本接口和 `repo:` 路径仅供方法对照，使用前核对当前工具和完整 schema。

绘图前先读 `~/.codex/presets/scientific-plot-defaults.json`。用户明确指定的样式优先。保持物理边距、字号和线宽，按内容选择 single、double 或 quad。其他版本的 `generic_line_preset.json` 只用于核对历史图稿。

Use Arial with fallback for unsupported glyphs, physical point sizes, the shared palettes and document-specific overrides. When symbols are enabled their default physical diameter is 9 pt (scatter area 81 pt²), not the source application's internal 3.6 setting. Unit labels use ASCII parentheses preceded by one space, such as `Energy (eV)`. Keep actual data units, normalization, reference and transformations correct.

Use the selected physical page dimensions. Keep physical margins and font/stroke/marker sizes when changing page dimensions. Test subplots, twins and locator-managed insets without flattening their relative arrangement. Default export is opaque white, PNG/PDF at 600 DPI with exact page size; SVG is available. Avoid tight-cropping that discards the chosen physical page.

For MACE training, use `mace_validation_curve` and the returned source-bound plot. Keep the recorded epoch indices and distinguish energy per atom, force components and stress components. Overlay up to eight comparable runs from the active learning dialog. Preserve the legend-to-task mapping and selected checkpoint epochs with the exported plot. The native training dataset dialog shares the same PNG/PDF/SVG export controls. See `repo:docs/mace-training.md`.

Structure and scalar-field visualization use shared atoms/fields and selection IDs. Positive/negative difference-density isosurfaces require distinct signed thresholds and units, structure alignment and source provenance. Rendering may sample data for performance; integration and scientific export require full resolution. Do not claim a JSON extension field or planned renderer has been implemented without actual runtime evidence.

The charge-analysis dialog can publish CHGDIFF and open the common field panel. Native VTK surfaces accept explicit display sampling, adjustable signed level/colors/opacity, geometry association and PNG capture. The panel identifies display sampling and requests independent full-resolution VASP density analysis for slices, plane means and integration. Slice PNG/PDF export uses the shared page preset and 600 DPI; viewport PNG capture uses pixel scaling, not an invented physical DPI. See `repo:docs/charge-difference-fields.md`. Sampled meshes and their areas remain display results; never use them as full-grid charge evidence.

## Local scientific references

先按问题查[判断与复算](references/decisions.md)。VIS01–08 对齐电化学原始数据与图示，VIS09–14 复查光谱、结构及路径，VIS15–18 解释误差、预测图和多组曲线。[审阅笔记索引](references/expert.md)另列入门示例。

库内引用的 @数字 表示从 0 起的段号，@T数字 表示从 1 起的表序号，@meta 表示记录字段。先区分来源实测、文献推断和教学算例，再用当前输入复核，引用时保留题号和原始记录号。

先读项目和用户的绘图规范。数值图使用可复现的绘图库或宿主原生图表，保留绘图数据、筛选条件和导出脚本。通过[知识检索](../chem-knowledge/SKILL.md)获取 `kind=curve` 原始列名和参照，或按[科学分析](../chem-scientific-analysis/SKILL.md)核对计算来源。

- 记录数据哈希、坐标变量与单位、能量或电位零点、归一分母、缺失点、独立重复和误差定义。数值重复的标签合并计数。
- 吸收谱查 `review:R13`，分开保存离散跃迁与展宽结果。轨迹误差查 `review:R29`。能带图查 `review:R27`，保留高对称路径与自旋标记。
- 结构图保留原子编号、晶胞、显示方向、周期镜像和颜色图例。差分场注明有符号阈值、单位及几何配准。渲染降采样与定量积分分别处理。
- 交付前复查端点、图例、刻度、裁切和标注，抽取数据点回算图上数值。区分示意、模拟和实验数据。
