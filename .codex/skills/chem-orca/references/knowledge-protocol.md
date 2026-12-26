# 判断 ORCA 的 CO₂ 频率表中零模与真实振动的区别

## 如何开始

先按[本地只读检索](../../chem-knowledge/SKILL.md#项目内只读检索)定位共享资料，进入 `chem-knowledge/assets/chemexpert-73` 目录后执行下方命令。用当前体系的文件或结构替换示例，并核对适用条件。

原始案例为 `case:cclib-1e6a6bafc03b4226e046`。关联审阅记录为 `review:R12`、`review:R13`、`review:R34`、`review:R79`。用 `action=get` 逐一读取，需要原文时沿 `links` 取源文件，按 `part` 回读，保留指纹和版本。若来源已变更，重新计算依赖量并记录差异。

## 按当前任务查证

对照问题是“正常退出能否确认这个构型是极小值？”。上面的 CO₂ 案例用于区分振动模式。下面另查 OR09 的两个位移失败案例，分别核对 `dvb_ir.out` 和 `dvb_raman.out`，不要把它们的诊断归给 CO₂。

```console
python3 -B search.py --mode lexical chem-orca --action workflow --kind diagnostic --other "ORCA2.8 dvb" --json
```

随 `other` 返回的 `hits` 来自这次检索。用实际命中的 ID、版本和定位回读来源。空页保留缺口，不得用默认示例补位。此算例的核对结果如下。

不能。位移输入读取多次失败，输出明确提示 Hessian 不完整。负频与零值仅供排障，不能据此解释驻点、计算光谱或热化学校正。 检查 case_diagnostic 中的具体行号。两个输出文件虽都正常结束，仍应分别核对其位移输入、读取错误和不完整 Hessian。

## 从笔记回到来源

对相关的审阅记录执行返回的 `trace_query`。检查 `review.review_flags` 和 `issues`，按 `next_offset` 读完相关段落及表行。用命中的 `query_args` 核实原句或单元格，分别标出原文、转写、复算与判断。笔记的 `quote_origin=review_note` 只能引用为审阅意见。遇到 `link_only` 时保留未绑定版本的说明。缺直接依据时报告证据缺口。

将输出张量的本征值、主轴和各向同性平均值分别对照实验量。检查是否有同一计算约定下的参照屏蔽、单位和换算定义。

拟答时将直接用到的 1 至 12 个 `location_id` 放入同一条 `trace` 请求的 `requirements` 数组项，填写 `location_ids`、`question`、`answer`。跨页可合查，换版后重取。查表另用 `readings` 指明位置、行名、完整表头、分量及拟报数值。需要差值或有符号百分数时用 `calculation` 复算。数值只核对显式申报项。位置无效时撤回该引文。逐条检查 `findings` 和 `source_flags`，核实后再引用。未触发提示不能证明结论成立。

## 检验步骤

先从实际材料中找到明确的依据，再应用下面的核对步骤。若所有候选段落都缺少所问的对象或关系，按题面要求直接返回证据不足，不挑最接近的一条拼凑答案。检查流程、题面和自身常识均不能替代来源。引用时只摘包含关键判断的连续短语，若有字数上限，逐字核对，去掉无关分句。比较题先说明是否可以直接等同。对于仍需换算或补证的情况，明确写出不能直接比较的原因。

屏蔽常数与化学位移是不同量，不能直接等同。只有确认核种、参照体系、单位和换算约定后才能比较。参见 [ORCA 核磁共振说明](https://orca-manual.mpi-muelheim.mpg.de/contents/spectroscopyproperties/nmr.html)。对激发能和强度也先核对定义与谱峰指派。

1. 先核对 ORCA 版本、任务块、电荷和多重度。对数值频率逐个检查被位移点的 SCF，定位参考结构的能量。

2. 以最终几何判定线性，逐行区分平移、转动、受约束与振动模式。保留原始零频和负频清单，检查模式方向。

3. 若给出吸收谱，保留跃迁能、振子强度和展宽函数。若给出 NMR，逐核记录屏蔽值、参考物、溶剂和同级别计算条件。

4. 分开计数正频、负频与打印为正零或负零的模式。出现大量零值时先查 Hessian 计算范围，不自动将其解释为平移或转动。

5. 解释原子电荷前记录电子结构方法、基组和电荷划分方案。多项同时改变时列出单变量对照的缺口，避免将部分电荷解释为形式氧化数。

## 证据不足时

最后一次单点能可能对应位移几何。没有完整 Hessian 和参考态对应信息时，避免把谱线或能量用于反应比较。

列出可改变判断的缺失数据与最小验证步骤。遇到互斥数据时，用 `action=compare` 比较两个记录，分别报告单位、适用条件、版本与无法对齐的字段。需要真人意见时保留未决状态。

## 交付与复查

至少交付频率行数、零模、正负频、参考几何索引和性质专用参照。每个结论注明来源、推导或复算、适用范围及反例。把原始数值和派生量分栏，保留单位与未舍入的中间值。运行结果需有本次任务的实际输出。库内示例只提供背景。

## 数值与出处

频率表应分列打印数、零频数、负频数组和最小正频，连同单位、几何和投影说明一起核实。零频不是虚频。

按题面列出所需字段、单位和顺序。支持 action=fields 的版本可用 other=get 查记录，other=reaction 查反应，other=tables 或 citations 配合 part 查表号或引文序号。引用每项的 field_id、记录版本和位置，核对原始值后再换算。text_span 只是文本片段。标记 excluded_by 的单元格不参与排名。无匹配证据时保留未知。

用 requirements 按提问顺序核对字段。用 `{"path":"exact_zeros"}` 查严格零值数，printed_frequencies 查总数，minimum_positive_cm_inverse 查最小正频。另查 negative_cm_inverse/count 和对应振动向量，保留原始零值与投影说明。

逐项查看 selection。仅 unique 返回选定字段。遇到 ambiguous 或 incomplete，补齐条件或分页重查。其余未匹配项留空，保留原文、更正和质量告警。

核对文字引文时，先用 `action=evidence` 配合 `other=search` 读取当前问题的候选段落。需要原文时，沿 `review_sources` 找原件，用记录 ID 和 `part` 回读。仅有链接、版本改变或来源不可用时保留疑点。先判断段落是否直接支持所问对象、条件与关系，证据不足就说明缺少什么。

有直接依据时，优先从 `spans` 选完整保留限定条件的短句。以相同查询和分页提交 `requirements`，每项给出 `span_id` 或 `passage_id` 与 `quote`，重复短语补上从零开始的 `start`。可带 `min_chars`、`max_chars` 和拟答 `answer`。用返回的 `citation.text`，不手抄或拼接。逐项处理 `needs_review` 的警示。即使 `located` 也只说明定位成功，须再查原文、单位、统计量和符号。部分匹配或仅有审阅笔记时不能据此断言原文支持结论。

审查更正时，先读 citation.review_flags 和 publication_notices。对有数值表映射的记录，沿 comparison_queries 用 `action=corrections` 读取原表和更正表。按行名与完整表头配对。表头不同须先核对单位和对象，再明确指定 replacement_header。仅有一侧、重复标签或合并单元格需另查原件。不得只引用已被更正的原值，也不能用署名更正推断数值失效。

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

核对 Hessian 的完整性、各位移任务、输入读取和最后作业段。频率表存在但位移失败时，禁止据该表判定极小值或计算热校正。
