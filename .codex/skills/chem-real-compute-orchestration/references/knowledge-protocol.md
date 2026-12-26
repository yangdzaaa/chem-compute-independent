# Q-Chem 计算报错后能否直接按历史修复动作重试

## 如何开始

按[项目内只读检索](../../chem-knowledge/SKILL.md#项目内只读检索)用 `codex-ops` 域的 `codex_ops_list_skills` 定位 `chem-knowledge`。从其 `SKILL.md` 所在目录进入 `assets/chemexpert-73`，用共享 Python 执行下方命令。若缺少只读索引，核对托管安装的共享技能目录，先查[判断与复算](decisions.md)，保留尚未核实的证据缺口。

Q-Chem 原始案例可用 `python3 -B search.py --mode lexical --action get diagnostic:atomate-61903545d736e00dc55d --part 0 --json` 读取。将命令中的记录 ID 依次换成关联审阅记录 `review:R17`、`review:R18`、`review:R33`、`review:R69`、`review:R73`。需要原文时沿 `links` 取源文件，按 `part` 回读，保留指纹和版本。若来源已变更，重新计算依赖量并记录差异。

## 按当前任务查证

对照问题是“末尾正常退出能否把整张势能面标为成功？”。下面使用存档算例的检索条件。换成当前任务的文件名、体系或论文关键词后，再核对首个候选和其他同名记录。

```console
python3 -B search.py --mode lexical chem-real-compute-orchestration --action workflow --kind diagnostic --other "Gaussian09 2D-PES-one-unconverged.log"
```

随 `other` 返回的 `hits` 来自这次检索。用实际命中的 ID、版本和定位回读来源。空页保留缺口，不得用默认示例补位。此算例的核对结果如下。

文件前部记录优化超步。必须回到对应扫描点判定，后续终止标志不能覆盖局部失败。

## 从笔记回到来源

对相关的审阅记录执行返回的 `trace_query`。检查 `review.review_flags` 和 `issues`，按 `next_offset` 读完相关段落及表行。用命中的 `query_args` 核实原句或单元格，分别标出原文、转写、复算与判断。笔记的 `quote_origin=review_note` 只能引用为审阅意见。遇到 `link_only` 时保留未绑定版本的说明。缺直接依据时报告证据缺口。

把作业、批脚本和子步骤的 ID 与退出码分列。缺步骤状态、应用结束标记或产物校验时，明确哪个环节仍未知，不从调度器状态补写。

拟答时将直接用到的 1 至 12 个 `location_id` 放入同一条 `trace` 请求的 `requirements` 数组项，填写 `location_ids`、`question`、`answer`。跨页可合查，换版后重取。查表另用 `readings` 指明位置、行名、完整表头、分量及拟报数值。需要差值或有符号百分数时用 `calculation` 复算。数值只核对显式申报项。位置无效时撤回该引文。逐条检查 `findings` 和 `source_flags`，核实后再引用。未触发提示不能证明结论成立。

## 检验步骤

先从实际材料中找到明确的依据，再应用下面的核对步骤。若所有候选段落都缺少所问的对象或关系，按题面要求直接返回证据不足，不挑最接近的一条拼凑答案。检查流程、题面和自身常识均不能替代来源。引用时只摘包含关键判断的连续短语，若有字数上限，逐字核对，去掉无关分句。比较题先说明是否可以直接等同。对于仍需换算或补证的情况，明确写出不能直接比较的原因。

区分调度器、作业脚本、每个计算步骤和科学收敛证据。调度器状态与某领域的报错案例互不替代。未找到该作业的步骤记录、退出码或原始输出时，逐项列出因而不能判定的状态。

1. 分离计划、提交、调度、程序、解析、科学判断六种状态，逐个绑定作业标识、输入记录、预期文件和实际文件。

2. 先找首个异常与末条有效科学输出。比较调度退出码、信号、程序终止标记和日志中的步号。核对同目录处置日志的作业与时间关系。

3. 把建议修改写成可回退的单因素差异。复查保留的几何和检查点是否兼容，列出资源上限与新旧结果的对照量。

4. 对照 case_trace 的原始输入、处置、改写输入、实际终止和关联测试。遇到修改后仍失败的记录，禁止把建议动作记为已验证修复。

5. 读取任务历史，逐次配对异常、纠错动作、新输入指纹和实际重跑输出。对照出版更正的涉及范围，区分作者信息更正、方法修订和数值修订。

## 证据不足时

没有修复后日志时标记效果未知。查询历史与生成方案本身不授权提交、覆盖文件或释放结果。

列出可改变判断的缺失数据与最小验证步骤。遇到互斥数据时，用 `action=compare` 比较两个记录，分别报告单位、适用条件、版本与无法对齐的字段。需要真人意见时保留未决状态。

## 交付与复查

至少交付状态时间线、首个异常、候选原因、处置来源、复验标准和执行权限。每个结论注明来源、推导或复算、适用范围及反例。把原始数值和派生量分栏，保留单位与未舍入的中间值。运行结果需有本次任务的实际输出。库内示例只提供背景。

## 数值与出处

把已定位的异常行数、修复记录数、退出标记和证据状态分别列出。line/count 为已记录的行号数，零只表示未定位。只有目录名时先检查完整输出。

按题面列出所需字段、单位和顺序。支持 action=fields 的版本可用 other=get 查记录，other=reaction 查反应，other=tables 或 citations 配合 part 查表号或引文序号。引用每项的 field_id、记录版本和位置，核对原始值后再换算。text_span 只是文本片段。标记 excluded_by 的单元格不参与排名。无匹配证据时保留未知。

用 requirements 按提问顺序核对字段。请求 `[{"path":"line"},{"path":"neighboring_corrections/count"},{"path":"outcome"}]` 分别取得日志原始行号、相邻纠错记录数和处置结论。line/count 不代表行号。若有异常行且 outcome 为 unverified，报告已发现异常、修复效果待核实。

逐项查看 selection。仅 unique 返回选定字段。遇到 ambiguous 或 incomplete，补齐条件或分页重查。其余未匹配项留空，保留原文、更正和质量告警。

核对文字引文时，先用 `action=evidence` 配合 `other=search` 读取当前问题的候选段落。需要原文时，沿 `review_sources` 找原件，用记录 ID 和 `part` 回读。仅有链接、版本改变或来源不可用时保留疑点。先判断段落是否直接支持所问对象、条件与关系，证据不足就说明缺少什么。

有直接依据时，优先从 `spans` 选完整保留限定条件的短句。以相同查询和分页提交 `requirements`，每项给出 `span_id` 或 `passage_id` 与 `quote`，重复短语补上从零开始的 `start`。可带 `min_chars`、`max_chars` 和拟答 `answer`。用返回的 `citation.text`，不手抄或拼接。逐项处理 `needs_review` 的警示。即使 `located` 也只说明定位成功，须再查原文、单位、统计量和符号。部分匹配或仅有审阅笔记时不能据此断言原文支持结论。

审查更正时，先读 citation.review_flags 和 publication_notices。对有数值表映射的记录，沿 comparison_queries 用 `action=corrections` 读取原表和更正表。按行名与完整表头配对。表头不同须先核对单位和对象，再明确指定 replacement_header。仅有一侧、重复标签或合并单元格需另查原件。不得只引用已被更正的原值，也不能用署名更正推断数值失效。

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

把 first_stop、first_limit 和 last_exit 对回原始日志行号，逐点复查扫描任务。最后一次正常结束不能抹去此前失败，需单独查找重算凭据。
