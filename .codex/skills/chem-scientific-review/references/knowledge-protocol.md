# 审阅 CO₂ 还原 Tafel 斜率能否唯一识别机理

## 如何开始

遇到公式更正时，先用 `formulas` 取原式的 `anchor`，沿 `formula_candidates[].query_args` 查询另一版并核对指纹、锚点和出版说明。查看 `review:R125` 的 5 个证据位置。若只有同号、版本变化或原文缺失，保留待核查状态。

使用只读服务 `literature-source / literature_local_search`，传入 `action=workflow` 和 `query=chem-scientific-review`。返回的案例用于验证步骤。处理其他体系时，另用该任务的结构或文件替换示例，并重新核对适用条件。

原始案例为 `paper:PMC7846806`。关联审阅记录为 `review:R04`、`review:R05`、`review:R06`、`review:R64`、`review:R65`、`review:R66`、`review:R67`、`review:R68`、`review:R71`、`review:R96`、`review:R97`、`review:R99`、`review:R103`、`review:R105`、`review:R106`、`review:R108`、`review:R109`、`review:R111`、`review:R72`。用 `action=get` 逐一读取，需要原文时沿 `links` 取源文件，按 `part` 回读，保留指纹和版本。若来源已变更，重新计算依赖量并记录差异。

## 按当前任务查证

对照问题是“活动度何以无量纲，原文是否另有更正？”。下面使用存档算例的检索条件。换成当前任务的文件名、体系或论文关键词后，再核对首个候选和其他同名记录。

```console
chem-compute knowledge chem-scientific-review --action workflow --kind paper --other "Tafel slopes microkinetic analysis aqueous electrocatalysis"
```

随 `other` 返回的 `hits` 来自这次检索。用实际命中的 ID、版本和定位回读来源。空页保留缺口，不得用默认示例补位。此算例的核对结果如下。

作者更正补明标准浓度假设，需与原文合读。不能直接把带单位的浓度代入无量纲活动度项。

## 从笔记回到来源

对相关的审阅记录执行返回的 `trace_query`。检查 `review.review_flags` 和 `issues`，按 `next_offset` 读完相关段落及表行。用命中的 `query_args` 核实原句或单元格，分别标出原文、转写、复算与判断。笔记的 `quote_origin=review_note` 只能引用为审阅意见。遇到 `link_only` 时保留未绑定版本的说明。缺直接依据时报告证据缺口。

逐项列出论文直接给出的观测值、分母及适用条件。归一化所需的电流、面积或活性位点未能一一对应时，将解释写成待核假设。

拟答时将直接用到的 1 至 12 个 `location_id` 放入同一条 `trace` 请求的 `requirements` 数组项，填写 `location_ids`、`question`、`answer`。跨页可合查，换版后重取。查表另用 `readings` 指明位置、行名、完整表头、分量及拟报数值。需要差值或有符号百分数时用 `calculation` 复算。数值只核对显式申报项。位置无效时撤回该引文。逐条检查 `findings` 和 `source_flags`，核实后再引用。未触发提示不能证明结论成立。

## 检验步骤

先从实际材料中找到明确的依据，再应用下面的核对步骤。若所有候选段落都缺少所问的对象或关系，按题面要求直接返回证据不足，不挑最接近的一条拼凑答案。检查流程、题面和自身常识均不能替代来源。引用时只摘包含关键判断的连续短语，若有字数上限，逐字核对，去掉无关分句。比较题先说明是否可以直接等同。对于仍需换算或补证的情况，明确写出不能直接比较的原因。

比较活性时列出每个数值的分子、分母、样品和测试条件。缺少位点定义或可达性时，说明当前只能比较哪一种表观指标，不把金属总量等同于活性位点数。

1. 把断言限制到明确材料、反应、测量条件与数据范围。首先定位作者原句及上下文，核对版本、方法和补充数据。

2. 列出原始观察量、拟合窗口、误差模型和替代机制。区分单一实验的估计与跨论文分布。查是否报告电阻降、覆盖度和传质限制。

3. 逐一列出可排除与未排除的解释，并给出最能区分它们的额外观测。记录每条更正、相反证据和审阅范围。

4. 用 tables 保留表头、脚注、行指纹和引用列，沿 citations 回原文核对修正约定。以 Ni(111) 和负载 Ni₄ 为例，区分重复引用、条件差异与零点能标注冲突。

5. 当 tables 返回 correction_required 时，沿 replacement_tables 读取正式更正。核对行名、类目数与阈值，在更正表上重算统计量，保留原表和更正表各自的指纹与结论适用范围。

6. 对同组成同反应式的不同来源，核对电子结构方法、色散、溶剂、自旋和洁净面 ID。存在 different_reference_basis 时列出各自的能量定义，不求跨参照差值或合并均值。

7. 对表内派生数据先检查单位闭合与分母。质量活性和比活性的排序可能相反。保留原始列、同参照下的复算和不可比原因。检查导数、拟合窗口和气相基准的结论敏感性。

8. 区分论文自身更正、引文中的关注声明及后续撤销。遇到 excluded_by 只排除指定行。保留原值、原始行指纹和更正依据。更新后重新确认版本。

## 证据不足时

题录、机器抽取或局部复算不能替代真人签署。若没有原始拟合数据，仅报告文献证据与不可独立核对的量。

列出可改变判断的缺失数据与最小验证步骤。遇到互斥数据时，用 `action=compare` 比较两个记录，分别报告单位、适用条件、版本与无法对齐的字段。需要真人意见时保留未决状态。

## 交付与复查

至少交付断言、原文锚点、适用条件、相反证据、判定依据和待签署范围。每个结论注明来源、推导或复算、适用范围及反例。把原始数值和派生量分栏，保留单位与未舍入的中间值。运行结果需有本次任务的实际输出。库内示例只提供背景。

## 数值与出处

读取被引文献时区分文后序号和声明的 PMC 编号，核对 scope 与 DOI，保留后续处理。引用告警只按其实际对象解释。

按题面列出所需字段、单位和顺序。支持 action=fields 的版本可用 other=get 查记录，other=reaction 查反应，other=tables 或 citations 配合 part 查表号或引文序号。引用每项的 field_id、记录版本和位置，核对原始值后再换算。text_span 只是文本片段。标记 excluded_by 的单元格不参与排名。无匹配证据时保留未知。

用 requirements 按提问顺序核对字段。指定 other=citations 与文后序号 part。可用 `{"scope":"cited_reference","relation":"expression-of-concern"}` 定位被引对象的声明，另取 citation/序号 字段确认引文位置，并检查后续更正。

逐项查看 selection。仅 unique 返回选定字段。遇到 ambiguous 或 incomplete，补齐条件或分页重查。其余未匹配项留空，保留原文、更正和质量告警。

核对文字引文时，先用 `action=evidence` 配合 `other=search` 读取当前问题的候选段落。需要原文时，沿 `review_sources` 找原件，用记录 ID 和 `part` 回读。仅有链接、版本改变或来源不可用时保留疑点。先判断段落是否直接支持所问对象、条件与关系，证据不足就说明缺少什么。

有直接依据时，优先从 `spans` 选完整保留限定条件的短句。以相同查询和分页提交 `requirements`，每项给出 `span_id` 或 `passage_id` 与 `quote`，重复短语补上从零开始的 `start`。可带 `min_chars`、`max_chars` 和拟答 `answer`。用返回的 `citation.text`，不手抄或拼接。逐项处理 `needs_review` 的警示。即使 `located` 也只说明定位成功，须再查原文、单位、统计量和符号。部分匹配或仅有审阅笔记时不能据此断言原文支持结论。

审查更正时，先读 citation.review_flags 和 publication_notices。对有数值表映射的记录，沿 comparison_queries 用 `action=corrections` 读取原表和更正表。按行名与完整表头配对。表头不同须先核对单位和对象，再明确指定 replacement_header。仅有一侧、重复标签或合并单元格需另查原件。不得只引用已被更正的原值，也不能用署名更正推断数值失效。

正式更正明确涉及某列时，仍须核对相邻列。若原表、更正表和补充材料互相矛盾，逐项记录原值、复核条件和待解问题，暂停受影响的排名。

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

先确认更正对应的版本和受影响的式子。检查活度所用标准态与速率常数单位，沿原始出处追溯，笔记不替代出版物。

### 论文的主表与补表统计不一致

先用 `action=quality`、`query=scf-nonsinglets-20261213` 查看原始质疑和每次补证。按 `evidence_chain` 的指纹分别回看 R121、R123 和 R124。换版的证据标记为 `stale`，重新查证后再引用。用 `action=trace`、`query=review:R124` 逐页取完主表、几何及补表定位。

先核对参与统计的分子名和重复次数，再按方法标签对应各列。逐项报告计算层级、基组、自旋分组、分母和舍入范围。对照 `diagnostic:scf-projections` 的 72 个差值。主表和补表的方法顺序不同。重排标签可能改变结论，须保留原表，说明哪部分需要作者数据。证据入口和复算命令见 `docs/knowledge-library.md` 中的 SCF 补表核查。
