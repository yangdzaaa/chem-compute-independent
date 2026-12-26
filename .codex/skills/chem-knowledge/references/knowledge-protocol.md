# 定位原始 NO 吸附坐标并核对来源与版本

## 如何开始

检索式号时用 `formulas`。`index` 表示索引顺序，`printed_label` 表示印刷式号。沿 `formula_candidates` 的查询参数取另一版本并核对 `fingerprint` 与 `anchor`。`read_source` 需要回到原件，不能把图片或 TeX 当作空公式。

先按[本地只读检索](../../chem-knowledge/SKILL.md#项目内只读检索)定位共享资料，进入 `chem-knowledge/assets/chemexpert-73` 目录后执行下方命令。用当前体系的文件或结构替换示例，并核对适用条件。

原始案例为 `structure:5b779e9d457afea5b2e9e08cbb8fd702`。关联审阅记录为 `review:R01`、`review:R02`、`review:R86`、`review:R98`、`review:R104`、`review:R107`、`review:R108`、`review:R109`、`review:R83`。用 `action=get` 逐一读取，需要原文时沿 `links` 取源文件，按 `part` 回读，保留指纹和版本。若来源已变更，重新计算依赖量并记录差异。

用 `AIMNet2 四氢呋喃` 查溶剂时，先看 `match=terminology` 和 `term_matches` 中的查询词、实际用词与命中位置。标签中的 THF 只用于找候选，继续沿来源核对模型版本、溶剂和隐式处理方式。若原文带有同位素标记，如 DMSO-d6，保留完整写法。遇到 Co 和 CO、Fe 和 FE 时核对大小写和上下文。关键词模式会折叠大小写。

默认混合检索支持中英文自然问句。看到 `match=partial` 时查看 `match_terms`，确认命中的词是否对应所需方法、体系和观测量。用条目 ID 回查 `action=get` 和原始定位，交叉检查单位与版本。需保留所有指定词时改用 `mode=lexical`。只有部分重合时，不把检索结果当作原文逐字引文。

## 按当前任务查证

对照问题是“仅凭这条材料能否逐式验证最大速率近似？”。下面使用存档算例的检索条件。换成当前任务的文件名、体系或论文关键词后，再核对首个候选和其他同名记录。

```console
python3 -B search.py --mode lexical chem-knowledge --action workflow --kind reference --other "maximum rates constituent steps" --json
```

随 `other` 返回的 `hits` 来自这次检索。用实际命中的 ID、版本和定位回读来源。空页保留缺口，不得用默认示例补位。此算例的核对结果如下。

仅有摘要，能定位单位化学计量数及其余步骤准平衡假设。逐式推导和例外必须回全文。

## 从笔记回到来源

对相关的审阅记录执行返回的 `trace_query`。检查 `review.review_flags` 和 `issues`，按 `next_offset` 读完相关段落及表行。用命中的 `query_args` 核实原句或单元格，分别标出原文、转写、复算与判断。笔记的 `quote_origin=review_note` 只能引用为审阅意见。遇到 `link_only` 时保留未绑定版本的说明。缺直接依据时报告证据缺口。

追溯更正或关注声明时，核对通知对象的 DOI、引用序号和版本。先判定它指向当前论文、引用文献还是补充文件，再说明影响的结论。

拟答时将直接用到的 1 至 12 个 `location_id` 放入同一条 `trace` 请求的 `requirements` 数组项，填写 `location_ids`、`question`、`answer`。跨页可合查，换版后重取。查表另用 `readings` 指明位置、行名、完整表头、分量及拟报数值。需要差值或有符号百分数时用 `calculation` 复算。数值只核对显式申报项。位置无效时撤回该引文。逐条检查 `findings` 和 `source_flags`，核实后再引用。未触发提示不能证明结论成立。

## 检验步骤

先从实际材料中找到明确的依据，再应用下面的核对步骤。若所有候选段落都缺少所问的对象或关系，按题面要求直接返回证据不足，不挑最接近的一条拼凑答案。检查流程、题面和自身常识均不能替代来源。引用时只摘包含关键判断的连续短语，若有字数上限，逐字核对，去掉无关分句。比较题先说明是否可以直接等同。对于仍需换算或补证的情况，明确写出不能直接比较的原因。

查数值、名次或计算条件时，把原文、正式更正和后续引用分开定位。若更正只列出个别行，逐行说明哪些可继续使用。缺更正正文时保留已知告警，勿凭同主题论文补写更正值。

1. 先用完整 ID、DOI 或关键参数精确查找，再用中英文同义词搜方法与情境。保留版本指纹和检索快照。

2. 依次追踪结构到反应再到出版记录。逐条核对 locator、文件散列和成员散列。查看相似候选是否属于同一版、不同构型或不同适用范围。

3. 比较两份反应前列出体系和计量、结构 ID、能量参照与单位。冲突需要能回到两份原件的证据，记录复查问题与责任范围。

4. 同时核对 publication_notices 和 quality_alerts。给轨迹建立回链，核验拓扑、原子身份、边界条件、单位、力场、采样器和版本，注明缺失项。

5. 有明确反应式时传 kind=reaction，保留晶面、气相标记、空位与有符号系数。核对 reaction_selection 的研究来源、方法和参照分组。多条命中时用 next_offset 取完各页，按结构 ID 复核。

6. 先检查全文元数据及全部摘要节点。图形摘要和亮点列表不能替代正文摘要。评论、案例报告和研究文章分别注明适用范围。无独立摘要时核查正文和文献类型，保留原始分类。

7. 检查 jats_notices 的 scope。cited_reference 必须按引文序号和 DOI 追踪到被引文献。查看后续更正或撤销声明，不把参考文献的告警写成宿主论文的出版状态。

## 证据不足时

没有直接命中时列出缺口。出处重复、题录、自动抽取和被隔离材料不得提高证据等级。

列出可改变判断的缺失数据与最小验证步骤。遇到互斥数据时，用 `action=compare` 比较两个记录，分别报告单位、适用条件、版本与无法对齐的字段。需要真人意见时保留未决状态。

## 交付与复查

至少交付可复查 ID、版本、原文段落、数据关系、候选冲突和缺口清单。每个结论注明来源、推导或复算、适用范围及反例。把原始数值和派生量分栏，保留单位与未舍入的中间值。运行结果需有本次任务的实际输出。库内示例只提供背景。

## 数值与出处

先看原表的 replacement_tables，按其中的 id 和 part 在更正文件内取表。区分打印表号与内部序号，以行条件和列标题重新对齐，保留原值与新值。

按题面列出所需字段、单位和顺序。支持 action=fields 的版本可用 other=get 查记录，other=reaction 查反应，other=tables 或 citations 配合 part 查表号或引文序号。引用每项的 field_id、记录版本和位置，核对原始值后再换算。text_span 只是文本片段。标记 excluded_by 的单元格不参与排名。无匹配证据时保留未知。

用 requirements 按提问顺序核对字段。如需原表第一行某泛函的名次，按原文列名传 `{"row":1,"header":["MN15"]}`。从原表取得 row_key 后在更正表按同一行键与表头重新查找。更正表的序号可核对 path 为 table/序号/ordinal 的定位字段。

逐项查看 selection。仅 unique 返回选定字段。遇到 ambiguous 或 incomplete，补齐条件或分页重查。其余未匹配项留空，保留原文、更正和质量告警。

核对文字引文时，先用 `action=evidence` 配合 `other=search` 读取当前问题的候选段落。需要原文时，沿 `review_sources` 找原件，用记录 ID 和 `part` 回读。仅有链接、版本改变或来源不可用时保留疑点。先判断段落是否直接支持所问对象、条件与关系，证据不足就说明缺少什么。

有直接依据时，优先从 `spans` 选完整保留限定条件的短句。以相同查询和分页提交 `requirements`，每项给出 `span_id` 或 `passage_id` 与 `quote`，重复短语补上从零开始的 `start`。可带 `min_chars`、`max_chars` 和拟答 `answer`。用返回的 `citation.text`，不手抄或拼接。逐项处理 `needs_review` 的警示。即使 `located` 也只说明定位成功，须再查原文、单位、统计量和符号。部分匹配或仅有审阅笔记时不能据此断言原文支持结论。

审查更正时，先读 citation.review_flags 和 publication_notices。对有数值表映射的记录，沿 comparison_queries 用 `action=corrections` 读取原表和更正表。按行名与完整表头配对。表头不同须先核对单位和对象，再明确指定 replacement_header。仅有一侧、重复标签或合并单元格需另查原件。不得只引用已被更正的原值，也不能用署名更正推断数值失效。

从审阅笔记读取 review_sources 和 support_sources，核对主证据与补充来源。引文收到关注声明时先查其作用范围，不能据此判定引用它的整篇论文已撤回。

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

沿 match_details.trace_query 回到笔记及相应原文。仅有摘要时明确适用条件和未核对推导，不能逐式背书。
