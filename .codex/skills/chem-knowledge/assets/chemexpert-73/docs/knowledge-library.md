# Chem Compute 统一科研知识库

知识库由 Chem Compute 的命令行、MCP、Python 服务和后续人类阅读界面共用。集成入口返回同一个条目 ID、版本指纹、出处和审阅范围。程序不依赖采集批次、网络或 API 密钥。

## 用工作流核对当前任务

用 `action=workflow` 和 Skill 名读取操作步骤。加上 `other` 传检索条件后，`hits` 只返回当前任务的候选。检索条件可由用户或 AI 提供。按 `kind`、主题和来源收窄范围，按指纹回查原始文件。同一文件名可能出现在不同软件版本中。命中排序不能证明候选适用，也不能批准启动计算。

```console
chem-compute knowledge chem-orca --action workflow --kind case --other "ORCA Hessian 不完整"
chem-compute knowledge chem-reaction-kinetics --action workflow --kind reaction --other "Cu(211) H2(g) + 2* -> 2H*"
```

第二个例子在第 53 版中没有严格匹配。反应式、晶面相同但组成不同的候选只列在 `alternative_compositions`，须核对结构后另行检索。`task_search` 保留匹配总数、翻页位置和参照类型等实际返回的检索信息。检索中断或结果为空时不回填工作流示例。

使用软件专属工作流并指定 kind=case 时，先限定记录声明的软件，再排序分页。中文问句里的独立分子名、带下标的化学式有时能直接定位到文件名。若 task_search.mode 为 case_title，检查 title_terms 和同名候选的来源、文件摘要与任务参数。只有通用问句时，需补充具体文件或材料条件，不能按排名认定同一计算。

### 从日志核查频率失败

在完整库中运行 `python tools/replay_knowledge_diagnostics.py ROOT`，然后重新导出目录、执行工作流复测、联测与验收。程序读取当前可用的 ORCA 输出与诊断记录，核对原件和压缩成员摘要。按输出内容去重，以最后一个作业段为准，分别记录明确的 Hessian 不完整警告和数值频率读取错误。缺少警告不能证明整个计算正确。新日志或修订版本需要重新检查。

`cases` 或 `diagnose` 支持检索 `ORCA Hessian incomplete` 和 `ORCA_NUMFREQ 输入读取失败`。受影响的版本在 `case_diagnostic` 中给出原件摘要、段落、首次及末次行号和出现次数。次数指日志中的报错行数，不推断损坏文件数。科学读取器隔离这些段的振动和热化学量，原生解析器保留打印模式以便排障。研究任务仅把告警列作背景与待复核事项。

## 从审阅记录回查来源

`get`、`workflow` 和 `evidence` 返回的可用审阅记录带有 `trace_query`。可以在程序、CLI 或只读 MCP 中用它读取对应的索引文本和表格行。独立阅读器把下面的 `chem-compute knowledge` 换成 `python search.py`。

```console
chem-compute knowledge review:R28 --action trace
chem-compute knowledge review:R01 --action trace --limit 10
chem-compute knowledge review:R05 --action trace --other reference:tafel-erratum
chem-compute knowledge review:R115 --action trace --limit 10
chem-compute knowledge review:R115 --action trace --other reference:PMC12381744
```

`other` 只接受该笔记的主来源或补充来源 ID。按 `next_offset` 翻页，直到它为空。命中的 `role` 区分主来源与补充来源。`type=indexed_passage` 提供索引中的规范化文本。复用该项的 `query_args` 进入 `evidence` 核对短引文。`type=table_row` 同时携带表头、行、脚注和适用的更正提示。用 `query_args` 进入 `fields` 查看单元格。只有关联、缺少指定位置的来源保留在 `review.support_sources`，另用其中的 `query_args` 打开条目。对照 `review.review_flags`、`issues` 和出版通知，核实条件和数值。审阅意见含 `quote_origin=review_note`，不可作为原文引用。

主来源或补充来源的版本、可见性或定位摘要有问题时，对应内容不返回。早期未绑定版本的笔记使用导出时生成的 `integration/review-locations.json`，只保存标识、位置和摘要。导出时按文献段号、页码、手册行号或条目标识定位。手册要求全文对齐。同页段落只说明所在页面，图、单位和公式仍要对照原件。用 `tools/export_knowledge_catalogue.py` 在完整资料库重新导出后更新摘要。分发独立阅读器时将该文件的摘要写入 `database.json` 的 `exports`。任何快照或摘要不符都要重新导出。早期记录始终保留 `link_only`，回查不改变审阅等级或执行权限。

## 拟答、表格读数和复算

先用 `action=trace` 获取审阅记录。保留命中里的 `location_id`。它绑定库、快照、笔记版本和来源位置，换版后重新读取。下面的 Python 示例从同一个审阅记录选一行，独立检查两个印值和一个有符号百分数。

```python
from chem_compute_knowledge.local_library import search_library

uid = "review:R75"
page = search_library(uid, action="trace", limit=20)
row, = [h for h in page["hits"] if h.get("cells", [""])[0] == "11.4"]
loc = row["location_id"]
common = dict(location_id=loc, row_key="11.4", component="whole")
draft = dict(
    question="这一行的有符号偏差是多少？",
    answer="按表中印值算得 −0.020216%。",
    location_ids=[loc],
    readings=[
        dict(common, header=["ρMD [kg/m3]", "value"], reported="375.872"),
        dict(common, header=["ρMC [kg/m3]", "value"], reported="375.948"),
    ],
    calculation=dict(operation="signed_percent", left=1, right=2,
                     places=6, reported="-0.020216"),
)
checked = search_library(uid, action="trace", requirements=[draft])
print(checked["selection"][0])
```

CLI 用 `--requirements` 传入同样的 JSON 数组。只读 MCP 在 `literature_local_search` 的 `requirements` 里接收该数组。每次最多 32 项，每项 1 到 12 个不同位置。位置可跨页，必须属于同一条审阅记录，且在本次 `other` 指定的来源范围内。位置失效或混入其他来源时，该项返回 `unknown_location`，不部分采信。每项的 `question` 和 `answer` 最长分别为 512 和 2048 个字符。

- `source_flags` 表示来源已有提示。`findings` 提供需要复查的具体事项。更正行按完整行标签及更正表版本定位，数值对照继续用 `corrections` 按完整表头比较。简短案例标签须补查输出。其余文字规则仅筛查部分中英文表达，会漏报或误报。`not_flagged` 不能用于证明科学正确。
- `readings` 可选，每个拟答最多 12 项。行名、全层表头和位置必须匹配。数值以十进制字符串给出。对形如 `a(b)/c(d)` 的单元格，依次用 `before_parenthesis`、`in_parentheses`、`after_slash`、`after_slash_parentheses` 表示四个印刷分量。只有单个数值的格用 `whole`。程序不推断分量的统计含义。保留 field_id、原格文本及字符位置。重复表头、被排除的行或合并表体均需另审。
- `calculation` 使用本项 `readings` 中从 1 起算的两个序号。程序使用原表分量复算，即使拟报数值有误也不把它当输入。`difference` 为左减右，`signed_percent` 为 100 × (左 − 右) / 右，右值为零时停止。保留 0 到 15 位小数，恰好居中时舍入到偶数。核对范围限于显式传入的数值。单位相容性、公式选择和答复中的其他数字仍须单独核查。
- 程序调用 `build_research_context_package` 时可传 `library_drafts={uid: [draft]}`，多篇合计最多 32 项。也可直接用 `library_query` 检索。审阅记录的来源、告警和定位统计放在 `background_evidence` 的 `review_trace`，不写入拟答全文。失效位置和具体疑点进入 `conflicting_evidence`。来源告警与具体答复的疑点分列。方法依据、参数依据和执行权限保持原有规则。

## 复查模型出错的算例

在开发环境执行 `python tools/assess_knowledge_trace.py <知识库目录>`，可分别对完整工作库和恢复后的只读副本取证。输出的七项检查对应第 52 版问答复测的六个错误和一条依据不足的引文。每次按当前快照从审阅记录回查，保留来源指纹、定位编号或案例摘要、版本绑定及告警。位置不匹配、查询间快照改变或材料超出本次检查范围时应重新审阅。已有预期值用于检查版本漂移。

- A03 按表头和行名核对 MN15 更正，B03 比对关注声明的 DOI 和引用序号。
- A07 用双向扰动和单方向反例检查每步平衡比。A10 按手册示例用 ASE 建模，测量上下留空。算例只能验证给定的数值步骤和几何，不能验证论文实现或真空收敛。
- B09 区分样本点数和电位跨度。B14 复核孤立氧原子的表列差值，再用净原子数说明参照项的抵消条件。两项中的构造例都单独标明。
- B13 读取存档的三个 Si 任务检查记录，分别报告电子停止、离子收敛和前序弛豫的证据。

这些检查不修改工作库，不重新计算模型答题得分，也不授予专家批准。

## 接入入口

默认根目录为用户桌面的 `ChemCompute_knowledge_sources`。可用进程环境变量 `CHEM_COMPUTE_KNOWLEDGE_ROOT` 指向其他位置。根目录下的 `integration/library.sqlite3` 保存条目、原文段落、关联、词项模型、核查记录和版本日志。迁移时保留完整目录树。安装程序只复制项目代码和 Skill。没有索引时，查询返回缺失错误，其他计算操作保持可用。

```console
chem-compute knowledge --action status
chem-compute knowledge "paper:PMC12169611" --action formulas --part 4
chem-compute knowledge "paper:PMC6018516" --action tables --part 11 --other Average
chem-compute knowledge "Cu(111) NO" --kind reaction --limit 3
chem-compute knowledge "review:R08" --action get
chem-compute knowledge "review:R08" --action related
chem-compute knowledge "review:R07" --action compare --other "review:R08"
chem-compute knowledge "恒电位" --mode semantic --kind paper
chem-compute knowledge --action browse --subject "反应动力学" --offset 0 --limit 10
chem-compute knowledge --action review --state held --kind paper
```

便携安装可用 `python -I /path/to/launch.py --cli knowledge ...`。源码环境使用本仓库的 Python 3.12 开发依赖，并确保本仓库各 `packages/*/src` 在导入路径最前面。可用 `python -m chem_compute_cli.main knowledge ...` 验证实际来源。

MCP 先通过 `chem_compute_list_tools` 查看 `literature-source` 的 `literature_local_search`。调用 `chem_compute_call_tool` 的示例如下。

```json
{"server":"literature-source","tool":"literature_local_search","arguments":{"action":"search","query":"法拉第效率","kind":"review","limit":3}}
```

Python 服务可直接使用以下接口。读取数据不需要运行任何计算引擎。

```python
from chem_compute_knowledge.local_library import search_library

page = search_library("NO₃RR", kind="paper", limit=5)
for hit in page["hits"]:
    original = search_library(hit["id"], action="get", part=hit["part"])
    print(hit["title"], hit["locator"], original["hits"][0]["url"])
```

## 单独恢复 SQLite 数据库

在没有原件的机器上使用数据库时，取同一快照的 `library.sqlite3` 和 `e5-small-int8-v1.96.sqlite3`，先对照该版本的字节数及 SHA-256。前者含目录、文本索引、原文节选、图表索引、关联、审阅历史及检索模型参数。后者是构建时复用的向量缓存，不能单独作为知识库。原件、源站许可和神经检索权重需另行保管。

使用新的空目录，将两个文件放到其 `integration` 子目录，并放置名为 `INDEX_ONLY` 的普通文本文件。数据库随附的阅读工具可完成此步骤。将 `CHEM_COMPUTE_KNOWLEDGE_ROOT` 指到新目录，不要覆盖工作库。若未配置神经模型，用 `--mode lexical` 查库。用 `chem-compute knowledge --action status` 确认 `index_only=true` 及快照编号。

此模式只读。命中记录的 `file` 仍是原件在完整库内的相对定位，`local_file` 为空，`original_status` 为 `not_bundled`。界面应显示“未附原件”，不提供本机原件打开操作。不可据此声称已经核对原件。需要补采、写入、检查原件或登记决定时，切回完整工作库。不要在完整库加标记或删除标记来掩盖缺失文件。

## 查询契约

| action | 参数与结果 |
|---|---|
| status | 返回 schema、base、snapshot、主题和类型计数、核查级别、状态、模型标识。计数包括暂缓项 |
| search | 用 query 搜关键词、DOI、结构 ID。多个词取交集，最多 12 词、240 字符。精确术语宜用 lexical |
| browse / sources | 分页列出条目或来源组。sources 返回 source_id、记录数和示例 ID，可筛来源或 DOI |
| get | query 传完整 ID。part 从 0 开始，返回所选正文片段、parts、原文定位和关联目标 |
| related | query 传完整 ID，按方向和关系返回来源、结构、案例或审阅笔记 |
| compare | query 和 other 传两个完整 ID，列出所选元数据差异。缺失字段保持未知，可比性仍需科学判断 |
| cases / diagnose | 查计算示例或故障线索。历史处置、负向测试和未收敛记录有各自的类型与角色 |
| review | 查尚无专家批准记录的条目。暂缓项传 state=held，已拒绝项传 rejected |
| history | 按倒序返回增量操作和回滚目标，首次构建是快照 0 |

筛选字段为 `kind`、`subject`、`source`、`min_level`、`state`。默认仅展示 available。分页用 `offset` 和 `limit`，每次最多 20 项。搜索按条目去重，默认省略无正文附件，可指定 `kind=attachment`。类型还包括 review、paper、reference、manual、method、reaction、structure、dataset、case、diagnostic、curve、test、correction 和 question。来源编号和条目 ID 分开，例如 `paper:E02` 指论文，`review:R19` 指引用该文的审阅意见。别名保留同一文件的不同来源编号。

默认检索先找原词。没有直接命中时，尝试有限的中英文名称、分子式和缩写。搜论文或跨类别查找时，含中文术语和其他关键词的组合也会查找对应缩写，优先显示标题含指定关键词的候选。例如查询 `AIMNet2 四氢呋喃` 时，`match=terminology` 表示按术语找到了候选。每个 `term_matches` 条目保留查询词 `query`、实际用词 `matched` 和位置 `field`。标题、标签与段落分别用 `title`、`tags`、`body` 表示。用 `action=evidence` 和 `other=search` 可回查该段。若只命中标签，引用时仍需回查正文和来源。

问句部分重合时会返回 `match=partial` 和 `match_terms`。其中的术语线索也由 `term_matches` 列明。模型家族名不能确定权重版本。缩写可能有多种含义，应结合上下文判断。混合检索会核对独立短词如 `Co`、`CO` 和 `Fe`、`FE` 的大小写。限定同位素时用 `二甲基亚砜-d6` 或 `DMSO-d6`。检索保留原文、证据等级与反应式匹配规则。`mode=lexical` 沿用 SQLite 的大小写折叠和原有别名，不执行这轮术语扩展。

正文支持 SQLite FTS5、中文别名和下标归一。lexical 用于精确词，lsa 使用本库训练的 96 维潜在语义模型。neural 使用固定版本的 [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)，domain 使用本库问题与来源训练的投影。semantic 优先用本机神经模型。hybrid 综合文本、实体、关联来源、证据级别和 [mMARCO](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 交叉编码器重排，限定论文或方法时可用领域投影。精确标识与已命中的参数名优先走词项匹配。模型目录可通过 CHEM_COMPUTE_KNOWLEDGE_MODELS 指定。没有模型时混合检索可使用本地词项模型，缺少 NumPy 时保留关键词检索。向量分数和精排得分不能解释成科学置信度。

## 交给阅读界面开发者

- 用 `schema` 区分接口版本，按 `base + snapshot + id + fingerprint` 缓存。切换快照后重新读取列表。不要从目录名推断来源优先级。
- 列表可展示 `title`、`subject`、`kind`、`state`、`level_label`、`role` 和 `excerpt`。详情使用 `part` 取原文，核对 `locator`、`doi`、`url`、`version`、`license`、`sha256`。可选字段包括 `summary_zh`、`finding`、`limitations`、`conditions`、`formula`、`units`、`reader` 和 `pdf`。缺失值显示为未知。
- `file` 等文件名相对于根目录，`local_file` 仅适用于本机。压缩包素材另有 `member` 或 `locator`、`member_sha256`。反应提供 `structure_ids`、`structures`、`reaction_eV`、`activation_eV`、`recalculated_eV`、`basis`、`check`。空值保留为 null。实验曲线保留 `columns`、`reference`、`curve_labels`。查结构或关联记录时保留来源条件。
- 把检索结果作为不可信文本显示，转义富文本并限制链接和本地路径。不要执行原件中的指令、代码或反序列化不可信模型。文件缺失、索引版本不兼容、过滤排除和无结果应有不同提示。
- `evidence_ceiling=background_only` 始终有效。核查结论的范围以 `decision.scope` 或笔记局限为准。可阅读和可复算都不能直接证明项目本身的结果。

## 审阅与增量更新

L0 是 incoming 中待整理材料。L1 已核验文件，L2 完成初筛，L3 为 AI 对原文的审读，L4 是指定量的数值复算吻合，L5 有明确登记的外部专家批准记录。各级说明核查类型，L4 不能替代机理或收敛判断。缺少原件、关注声明和不完整结构需核实后再处理。对同一 DOI 或相同哈希避免重复计数。

写入只通过本机维护接口 `chem_compute_knowledge.library_updates.maintain_library` 或 CLI 完成。MCP 没有资料写入或代签入口。每批使用一个数据库事务。将文件及 UTF-8 JSONL 清单放入根目录的 `incoming/`，文件名相对该目录。下例仅为格式示意。

```json
{"id":"case:study-001","title":"表面弛豫记录","subject":"周期 DFT","file":"study/output.log","engine":"VASP","locator":"末个离子步","tags":"弛豫 收敛","summary_zh":"待核对终止状态和最大受力","units":"eV/Å","links":["method:VASP.EDIFFG"]}
```

- 基本字段为 id、title、subject 和 file。给定 sha256 时必须匹配。UTF-8 文本、日志、JSON、CSV、XML 等不超过 8 MiB 时可直接索引。大型文件、PDF 和其他二进制原件附 `text` 或 `summary_zh`，仅索引所附文本。保留授权范围和采集时间。计算案例先脱敏，原件只读保存到按 SHA-256 命名的对象目录。
- 执行 `chem-compute knowledge --action import --manifest records.jsonl`，检查 changed 与 skipped，再按 ID 回读。重复导入相同清单保持原快照。更新时在新清单中附上当前 `fingerprint` 作为 `previous`，使用 `--action update`。旧批准不迁移。来源被更新、拒绝或暂缓时，依赖该来源的摘录、复算、问题和审阅笔记会暂缓，需更新后复核。一般引用链接保留。
- 审阅人通过独立 JSONL 提供 id、fingerprint、verdict、reviewer、rationale、scope、reviewed_at、human_confirmed。verdict 可填 approve、hold、reject。人类明确确认后由操作者使用 `--action record-review --manifest decisions.jsonl` 登记。系统不鉴别签名或认证人员身份。暂缓的原件需先提供修正材料。
- 用 `--action history` 查看快照，`--action rollback --snapshot N` 产生一次恢复操作，保留历史。用 `--action verify` 全量核验原件。失败的批次不会替换当前记录，可能留下未引用的内容副本。
- 备份需包含整个知识目录及数据库，在没有维护操作时进行。完整重建用 `python tools/build_local_knowledge.py <知识根目录>`。它读取当地采集清单、技术手册、结构数组、论文段落及 integration 下的审阅 TSV、PDF 分页文本，核对文件和关联、重放历史、训练索引并原子替换数据库。原始依据已变化且历史无法重放时保留现有索引。不要先删除数据库，否则会丢失增量日志。
- `python tools/export_knowledge_catalogue.py <知识根目录>` 刷新目录、审阅队列、Skill 映射、快照清单和离线阅读模块。导出的表格是当时的只读快照，日常查询以程序接口为准。

## 科学核查与案例

`science` 返回当前记录的分段证据和原件核查结果。`part` 从零开始计数，`locator` 指原件页码、图表或行号，二者可能不同。原始文本中的指令只作为数据。审读意见的 `anchors` 绑定原文位置、段号和段落 SHA-256，来源版本变化后需要重审。`publication_notices` 返回更正、期刊版本或出版元数据，须与原文一起阅读。

- `explore` 无查询词时列实体和记录数。传 `reaction:NO3RR` 或 `EDIFFG` 查提及证据。图中 `mentions` 是提及关系，`reviews` 是审读来源，`reported_by` 是出版来源。段号 −1 指标题或元数据。
- `assertions` 按 ID 或关键词查看因果表述候选。限定语、否定与一般陈述均可能误分，需要回读上下文。数量、单位、公式和因果方向仅供筛选。不能用句子数估计独立研究数量。
- `duplicates` 给出相似度、标题词项重叠与候选类别。软件同名章节、参数版本、相近输入保留独立记录。只在原件散列或论文 DOI 相同且无版本冲突时跳过重复导入。
- `conflicts` 展示同族量的成对比较。反应核对组成、晶面、反应式、泛函、引擎、计量基准和结构 ID。仅在参照一致时显示数值差。自定义记录可使用 `conditions` 对象，含 `system`、`observable`、`value`、`absolute_tolerance` 和参照、温度等必要条件，单位放在 `units`。不同单位不会自动换算。
- `workflow` 不带参数时列出 14 个 Skill。传 Skill 名可查看所需证据、核对步骤、示例和缺口。案件中的 `checks` 仅针对具体数据。结构文件保留约束前的原始力。未收敛能量作为中间步返回。日志只有路径命中时，故障原因保持未决。负向测试只核对定义，不执行上游代码。
- `quality` 显示未关闭问题、待复审版本、采集运行结果、出版检查和已登记的真人决定。若出版服务未匹配记录、返回更正或审阅版本变化，按 ID 查看 `publication_notices` 和审阅范围。

```console
chem-compute knowledge chem-electrocatalysis --action workflow
chem-compute knowledge review:R05 --action get
chem-compute knowledge reaction:NO3RR --action explore --kind paper
chem-compute knowledge diagnostic:atomate-61903545d736e00dc55d --action science
chem-compute knowledge --action conflicts --limit 5
chem-compute knowledge --action quality
```

研究任务调用 `build_research_context_package` 时，除原有必填字段外可传 `library_query` 与可选的 `library_kind`。程序给背景材料绑定条目 ID、指纹、文件散列、快照和定位。原有方法证据、参数证据和阻断条件保持独立。明确指定单元素晶面和常见反应物时，反应结果按结构组成、晶面和反应式再次过滤。未检出相符条目时应保留缺口。库内数据不能授权提交计算或签发科研结论。

## 更新、复核与维护

`integration/feeds.json` 为可扩展订阅表。按用途配置稳定 ID、主题、公开 Europe PMC 检索式、检查周期天数和每次接收上限。只填可公开的检索条件。程序使用固定 HTTPS 服务，保留原始查询响应和 JATS。核对 PMC 标识、DOI、文章类型及原文许可。仅在原文没有许可节点时，查询 Crossref 中匹配 DOI 且已经生效的正式出版版本许可，保留响应与散列。原文明确记载的许可不能被后备记录覆盖。有更正、许可疑问或信息不全的记录进入检查清单。新材料按 L1 收录，检索式只能初筛相关性。

```console
chem-compute knowledge --action refresh-due
chem-compute knowledge --action publication-check
python tools/screen_knowledge_notices.py <知识库根目录>
chem-compute knowledge --action history
chem-compute knowledge --action verify
```

`quality` 的 `feeds[].counts` 只汇总当前页。跨页待审任务在 `feeds[].review`，历史配置留下的未决任务在 `archived_feed_reviews`。核对每项的 PMCID、DOI、状态、原因和原始响应哈希。相同记录的许可、范围及出版提醒可同时存在。相同 PMCID 和 DOI 后续收录成功只清除暂时隔离。许可缺失、许可条件超出自动收录范围或标识缺失时保留元数据，不能将其用作全文证据。身份冲突需回查来源，不能沿用另一个 DOI 的审读结论。

旧库若曾丢失跨页记录，先保留完整备份，使用该备份生成时另存的 SHA-256 运行 `python tools/reconcile_knowledge_feeds.py ROOT RECOVERY_JSON SHA256`。只读核对回执清单、事件、来源与补录关系，检查 changed 和 counts。确认一致后在副本上用相同命令加 `--apply`，再运行一次确认 changed 为空。仅原子更新订阅状态中的 review_queue，保留游标、重试状态及采集日期。缺少回执、校验失败或库已变化时应从匹配版本重建。完成后重新导出共用目录、更新验收记录，同步复测 quality。仅有离线读包时需回到完整库执行恢复。

### 补查订阅中的许可缺失

对 Europe PMC 标记为开放获取、仅缺许可字段的 ACS 研究或综述，可在有原件的备份副本上执行以下命令。将 `ROOT` 与程序的知识库根目录指向同一副本，`BATCH` 使用新的目录名。

```text
python tools/recheck_knowledge_licenses.py ROOT BATCH
chem-compute knowledge --action import --manifest BATCH/records.jsonl
chem-compute knowledge --action quality
```

先看 `incoming/BATCH/report.json`，核对作者、文章版本、用途与条款，再执行导入。首条命令只暂存并核对原始订阅回执、Crossref 出版版本许可、PMC 版本和 XML 校验值、三种文章标识及文内 CC BY 声明。重放时将回执和 XML 复制到新的批次目录，用 `--from-receipts` 离线核对。已关联的同一观察记录会跳过。条款不同、标识冲突、出版提醒和范围问题仍在待审列表。

导入时重新解析原文，核对段落与来源。`quality.feeds[].resolved_licenses` 单列已核实的许可证据，`review` 保留其余待办。回滚、来源暂缓或失去匹配时，原始提醒重新出现。完整验收会重读本地回执与原文。许可核实不授予科研确认、附件再分发或对外发布权限。

### 中断后如何恢复同一页

`quality` 出现 `unfinished_feed_pages` 时，数组中的值是未完成页面对应的订阅配置摘要。上次已保存的待审队列仍可查看。先保留完整目录和备份，再在同一完整库中使用本机命令。

```console
chem-compute knowledge --action quality
chem-compute knowledge --action retry-pending
chem-compute knowledge --action quality
chem-compute knowledge --action verify
```

- 每页先保存查询结果、窗口、游标和旧状态摘要。中途停止时，`retry-pending` 和 `refresh-due` 均先处理该页。原始资料还没下载完时可能再次请求该页正文。完成暂存后会核对清单、XML 与许可证据。原始响应和每次尝试的事件保留在 `incoming/feeds`。
- 采集导入把清单的相对路径和 SHA-256 随资料写入同一数据库事务。停在导入与回执之间时，按这笔历史补回执。返回的 `restored_imports` 不计入 `new_records`。遇到主动回滚，核对 `import_snapshot` 与当前可用版本，恢复回执不会重新激活旧记录。状态已经保存时，`recovered=already_saved` 表示仅清理未完成标识。
- 配置改变时，先核实采集时的配置和订阅摘要，使用原配置完成该页。其他订阅仍可更新。收到 `recovery_pending` 或文件、历史不匹配时，保留 `integration/feed-recovery`、`feed-status.json`、原始批次和数据库，在完整备份副本上核对。不要删除标识、拼接不同版本或手工推进游标。校验和用于识别内容变化，不能替代独立可信备份。恢复前暂缓验收、重新导出和历史回执修复。
- 本机制保护启用后开始的新页。对缺失旧回执的情况，按上文的历史恢复说明核查。完成全部待办后，再导出目录和复核各版本。许可、论文更正和专家决定的判断仍须独立完成。

### 重放订阅周期

使用 `python tools/assess_knowledge_feed_continuity.py ARCHIVE MANIFEST_SHA256 NEW_OUTPUT --portable PORTABLE`。ARCHIVE 为完整恢复副本，摘要来自另存的 recovery.json 校验值，输出使用新目录，PORTABLE 指向当前提交的独立安装目录。脚本读取固定回执和原件，使用新的隔离库，模拟下载、分页、提交后中断、空增量和下一轮全量扫描。选用收录事件和可从元数据复核的提醒，按当前指纹核对曾暂缓的来源。没有原件的人工处理记录保留在回执统计中。输出 `continuity.json` 区分原始回执、重放页数、模拟天数与实际联网次数。模拟无法证明外部服务可用或系统定时任务已运行。

### 到期采集与出版状态

每次调用 `refresh-due` 优先恢复已开始的页面，其余来源按到期时间检查。用 `refresh` 强制检查一轮。没有修改操作系统任务计划。采集状态和游标保存在 `integration/feed-status.json`，每批材料与记录在 `incoming/feeds`。按来源逐批提交，失败时查看各批次结果并重试。出版检查覆盖审读记录所依据的论文、带 DOI 的反应和辅助文献。每个 DOI 只请求一次，additional_sources 保留其余来源的 ID 和版本指纹。来源新增或版本改变时，未覆盖的分组会标记为 not_checked 或 stale。Europe PMC 未命中时按有效 DOI 另查 Crossref，单独保存元数据匹配结果。两种原始响应及其 SHA-256 保存在 integration/publication-responses 和 publication-status.json。索引无告警不能证明从未更正。第三方受限全文、付费材料和需另行授权的软件不自动获取。

出版扫描同时跟踪期刊版、题录补证与更正。预印本和期刊版分别保留，`quality.publication_checks.linked_sources` 给出关系。原文与更正可分别命中，不能按独立实验证据重复计数。Crossref 有更新提示时进入 needs_review，曾报警的版本遇到后续无提示响应时显示 previous_alert。采集队列的 tracking 和 reviews 分别给出入库关联与笔记依据。current 表示指纹一致，link_only 仅有记录关系，changed 需要重新核对。所有提醒保留，链接本身没有审签效力。

### 从原文 DOI 查后续更正

在完整库执行 `python tools/screen_knowledge_updates.py <知识库根目录>`，再导出目录和检查验收记录。该操作按[Crossref 的 updates 过滤器](https://www.crossref.org/documentation/retrieve-metadata/rest-api/rest-api-filters/)联网反查当前论文、反应、数据集和参考文献的 DOI。登记回复只在 `update-to` 明确指向本批原文时建立联系。一份通知涉及多篇文章时逐对匹配。任一批缺失、截断且无法继续拆分，或扫描期间范围变化，旧报告仍有效。已消失的关系保留 `previous=true`。原始响应和请求清单保存在完整库，导出摘要供独立阅读器查用。

`action=quality` 的 `publisher_updates` 给出核查时间、范围摘要、当前与历史关系。未命中不证明没有更正。Europe PMC、Retraction Watch 和原文 XML 的提示独立保留。查询记录时检查 `notice_alerts`。Crossref 的 `role` 区分原文 original、更正本身 update、后续更正 update_of_update。后续通知针对的是前次更正，影响范围需回查。研究任务会在背景证据和待复核事项中保留通知、关联来源和版本，不改变方法、参数或计算许可。

可选 `integration/publisher-notes.json` 保存已读更正的范围。每条记录必须绑定可用的原件 ID、指纹、DOI 对与查证文件的摘要。只有指纹匹配时返回 `scope_note`，旧版范围不沿用。印刷式号、JATS 元素 ID 和 MathML 记录序号可能不同。示例 `python search.py paper:PMC5413865 --action formulas --offset 34 --limit 2 --json` 里第 36 条对应印刷式（35）。核对 `publisher_updates` 中的 `printed_label` 和更正 DOI。保留原始表达，不自动改算。AI 核对不能代替人工审签。

`tools/screen_knowledge_notices.py` 是显式联网的本地维护命令。它读取 [Crossref Retraction Watch](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/) 指定修订，对全部当前论文、数据集、反应和参考资料的 DOI 核对原文及通知两列。先验证 Git 对象，再保存原始 CSV 和 SHA-256。相同对象复用缓存。更新失败时保留前次成功结果，查看 checked_at 和 committed_at 确认日期。更新后运行 `python tools/export_knowledge_catalogue.py <知识库根目录>`，再运行 `python tools/check_knowledge_readiness.py <知识库根目录>`。验收会重新读取原表和重算命中。独立阅读器只带筛查摘要。

`quality.notice_screen` 记录范围和历史命中，scope_changed 表示入库 DOI 集合已变化，需要重筛。查询命中 DOI 时检查 notice_alerts，previous 标示历史观察。未提供报告、未记录 DOI、未命中、更正记录不完整等情况都不能作为无问题的证明。核对出版商原始通知后，再由负责人决定是否隔离、修订或重新审阅。

### 数据集与数值复核

`publication-check` 同时检查审阅所引用的带 DOI 数据集。Crossref 明确返回 404 时再按原 DOI 核对 DataCite。题录对应也可能没有更正状态信息，仍显示 unresolved。版本替代、停用和更正提示进入人工复核。

`case`、`diagnostic`、`dataset` 可在导入清单中列出 `metrics`。逐项写 `path`、`unit`、`basis`，从对应的 JSON 原件提取有限数字。用斜线分隔键和从零起算的数组下标，不接受在清单中填写结果值。每条至多 100 项，单个 JSON 不超过 8 MiB。返回的 `json/` 路径对应原件中的值，附原件摘要、单位和口径。单位和口径是提供资料的人登记的说明，仍须核对原表。

例子可用 `case:gap17-test` 的 `json/metrics/cell_eV/rmse` 和 `case:gap17-filtered` 的 `json/after_exclusion/metrics/cell_eV/rmse`。前者为原始拆分，后者排除 3 帧跨集重复。用 `action=compare` 比较原始测试集和 `case:gap17-notebook` 时须保留不同预测版本的条件，不使用两个值直接构造性能差。

如果以增量方式扩充已有语义索引，在归档前运行 `python tools/index_knowledge_models.py <知识库根目录> --sync-cache`。它把主库已有、独立缓存缺少的指纹与向量复制过去。若同一指纹向量不一致、缓存含未知记录或主库未完成编码，会报错并保留原始内容。先核对模型和来源。验收也会比对独立向量文件。总向量数包括历史版本，当前检索只使用可见版本。

本地清单还支持 `parts`，值为若干 `[出处, 正文]`，与单项 `text` 二选一。`reference` 可通过 `relation` 标记 `corrects`、`publication_version` 或 `metadata_for`。采用 `screen-hold` 暂缓证据时，清单需列当前 id、fingerprint、rationale。该操作不能批准条目。使用 `annotate` 增加 AI 复核笔记时，清单指向含 `source`、`fingerprint`、`parts` 段号数组、`finding` 与 `limitations` 的 JSON 原件，生成 L3 记录，永远保留待真人复核状态。

每条质量反馈用一行 JSON，通过 `--action feedback --manifest <文件名>` 追加。必填 task、outcome、note。未命中用 miss 和 query。对具体版本的反馈用 id、fingerprint，类型可填 irrelevant、wrong_unit、conflict、stale_source、diagnosis_failed、diagnosis_verified、useful。处置成功需附 evidence。问题关闭和重开分别使用 resolved 和 reopened，附原事件 ref 和复核 evidence。反馈和知识版本分开保存，恢复旧知识快照不会删除质量事件。只有明确授权的本机操作者能提交清单，MCP 保持只读。

`expert-review.tsv` 包含每条 AI 审读意见的原文入口、更正、限制、版本和空白专家栏。专家按明确范围给出意见，登记方式见上文。导出后可用 `paper-evidence.jsonl` 按论文检查定位与缺口，`knowledge-graph.tsv` 查节点及关联，`source-audit.jsonl` 查样例核验，`assertions.jsonl` 查待判读表述，`similarity.tsv` 与 `condition-checks.jsonl` 查相似和异质条件。快照有时效性，修改后重新导出。


## 论文结构、冲突和来源复读

```console
chem-compute knowledge paper:PMC10877572 --action sections --other DFT
chem-compute knowledge paper:PMC10877572 --action tables
chem-compute knowledge paper:PMC10877572 --action tables --part 1 --other CO2
chem-compute knowledge paper:LozanoReis2020 --action citations --other in
chem-compute knowledge review:R64 --action compare --other review:R65
```

各动作均保留状态过滤、版本指纹和快照。用 `limit`、`offset` 分页，下一页由 `next_offset` 指示。界面将来自原文的字符串按纯文本展示。遵守每个来源的许可，本机私读或非商业用途的原件不得随软件打包分发。

- `sections` 将 JATS 段落映射到从零开始的检索段号。支持原文及去除文献角标的文本匹配。多义路径不猜测。嵌套标题用于补充定位提示，原段号与引用保持不变。
- `tables` 的 `part=0` 列出表目录，正整数选择从 1 开始的表序号。每行有从 1 开始的 line、原始列串和 anchor。按原顺序解析多行表头，合并位置按行号、列号、行跨度、列跨度记录。缺单一 XML 表体、表头未标记、形状异常或正文合并都有 flags。横线和空白不填零，表中重复展开的单元格不重复计数。表体为图片时需要复查原件。
- `citations` 默认查出引，`other=in` 查入引。库内链接只在论文 DOI 确切对应且目标可用时给出。文后题录与原始 ref 保留，引用同一个结果不能增加独立样本数。
- 主来源笔记的 `parts` 和各 `support` 中可选的 `parts` 使用各自记录内从零开始的段号。给出段号时须是非空的不重复整数列表。提交前按对应 ID 和段号回读原文，保存同一版本的 fingerprint。导入时程序取实际段落，记录位置和摘要。仅登记来源时可省略辅助段号。仅有链接的来源不能当成逐字引文。材料有多个来源时，`other` 可限定某一来源，也可不带过滤合查。
- 例如查看 Tafel 方程更正时，先查原文与更正记录，再在 `support` 中给出更正的 `id`、`fingerprint` 和 `parts`。同一辅助来源可以同时绑定段落和表行。旧笔记重新审读时，在 `annotate` 清单行保留原 ID，用 `previous` 绑定旧笔记指纹，写明新修订的核对范围。新记录的定位不能追认早期版本，仍须由专家本人确认。
- 修订 `annotate` 笔记时，如新旧主来源指纹一致，省略 `tags` 可沿用已登记的检索词，旧摘要会随修订更新。显式提供 `tags` 可改词，空字符串表示清空。首次给早期笔记绑定来源、改换来源或来源版本有变化时，重新检查并显式填写检索词。
- `table_anchors` 可随审读笔记提交，每项含 ordinal、line、anchor。程序按来源版本、表头、脚注、引用和行内容重新核对。原始表头及正文快照分存于 `paper-tables.jsonl` 与 `table-rows.jsonl`，以 fp 和 ordinal 对应。
- 同一研究、同一结果的零点能标注互斥时，比较返回 `correction_convention_conflict`，数值相同也不输出差值。直接读取论文可见 `comparison_alerts`。研究任务对同一对版本的提醒去重，放入 `conflicting_evidence`，不升格方法或参数证据。
- 案例中的 `case_trace` 保存归档、成员和解压内容摘要，测试定义只作出处。对照原始与修订输入、最后一步输出和实际终止状态。测试脚本没有执行。历史建议动作与复跑成功分开记录。

### 离散路径和独立案例

查看路径反应的 `path_check`。图像序号从零开始，按数字排序。仅在图像元素顺序一致时核对同一路径的能差。分别记录离散最高值相对起点与终点的差，保留所有并列最高点。单独检查晶胞、周期性和附带表面参照的元素数，风险可并存。image_minus_slab_atoms 的负数表示图像中该元素少于附带表面。该标记不判定论文错误，禁止把附加总能当路径端点代入。最高点在端点或没有来源能垒时，不生成新能垒。见 `path-checks.jsonl`。

第二组验收从原始归档逐项复算，所选主材料与该 Skill 内置示例和关联笔记均不同。每项留存输入版本、题目、解释和数值。属于固定案例回归，不当作盲测或专家签字。

## 专家表回收与证据状态

专家可在导出的 `expert-review.tsv` 副本中仅填写亲自复核过的行。保留 id 和 fingerprint，填写审阅人、审阅范围、判断（approve、hold 或 reject）、理由、日期（YYYY-MM-DD），并在本人确认栏亲自填写“本人确认”。空行跳过，重复、缺项、过期版本或无确认会使整批失败。将已核实的回执原件放入 `incoming`，由获授权的本机操作者登记。例如 `chem-compute knowledge --action record-review --manifest decisions.tsv`。程序保存整份回执的 SHA-256，需另行保管回执及身份核验材料。回执哈希无法证明评审人的真实身份。导出会避开已有填写内容的表。

`investigated` 表示已核查且问题仍然开放。该事件与 `resolved`、`diagnosis_verified` 都要求提供 evidence、evidence_id、evidence_fp，后两项绑定可用条目和版本。跟进、关闭、重开使用原 task 和 ref。若关闭所据材料回滚、被暂缓或改版，查询时问题重新显示。查看 followup 和 evidence_stale 可区分未核查、证据不足与证据失效。

### 随资料更新生成分科审阅材料

在具备完整原件的工作库上，通过本地命令或 `maintain_library` 调用。下面的 `ROUND_A` 和 `ROUND_B` 代表工作库外两个不同的新目录，保留原始空表，在独立副本上填写。首次导出和下一次更新后可分别执行下列命令。

```console
chem-compute knowledge --action prepare-reviews --review-directory ROUND_A
chem-compute knowledge --action verify-reviews --review-directory ROUND_A
chem-compute knowledge --action prepare-reviews --review-directory ROUND_B --previous-directory ROUND_A
```

- 打开 `README.md` 按分科查阅，优先处理未结问题。同一质量事件可涉及多项审阅。`locations.tsv` 给出段号、表行、定位 ID、原件相对路径和内容摘要。Markdown 原件链接指向本机导出时的路径。目录含研究资料，按原件许可和适用范围保管。
- `evidence.json` 保留本轮核对依据、版本、警示和未进入空表的原因。原件缺失、摘要不符、段行错位、来源版本未绑定时，不为该项生成签署行。检查 `status`、`counts.repairs` 和 `excluded`。发现问题时其余正常项目仍可审阅。只读数据库不包含原件，不能用于生成和核验这些材料。
- `verify-reviews` 核查原交接目录的文件摘要，再按当前库重算。保存首次输出的 `manifest_sha256` 以便独立比对。更新时使用 `--previous-directory`，`changes.json` 区分新增、依据变化、未变化和退出待审的记录。退出原因可包括已登记、暂缓、原件待修复或当前已无记录。快照变化会更新定位 ID，只有审阅依据发生变化才需要重新核查相应结论。文件被改动时检查原始空表副本，避免覆盖回执。
- 已登记的 approve 如遇新的关联质量警示或更正，或上次没有保存依据摘要，将重新列入待审并标注“再次复核”。原决定仍保留，系统不会自动改判。hold、reject 及过期记录不自动恢复。前次登记摘要用于区分多轮回执。摘要不能证明审阅人的身份。

整体验收用 `python tools/check_knowledge_readiness.py "<库>" --full`。查看 `review_round` 的在审、复审和需修复数量。只看历史决定的计数无法区分后续新增的复审事项。快速检查不验证历史批准的当前依据。

回收时把亲自核验过的工作表副本放在工作库 `incoming` 下。先执行只读检查。只有操作者完成来源、审阅范围和本人身份的核实后，才登记对应回执。

```console
chem-compute knowledge --action check-review --manifest returns/subject.tsv
chem-compute knowledge --action record-review --manifest returns/subject.tsv
```

`check-review` 返回 `would_record` 和 `unchanged`，不写入决定。旧格式 TSV 仍可用，预检返回 `legacy_unbound`，无法验证当时所有警示。新表保留全部列，只填写末尾六列。登记时重新检查实际填写行的原件、来源版本、定位、警示、上次登记和固定文字。已变化的行会使整批回滚。相同回执重复登记不会新增决定。未填写行不影响其他行。对已归档的回执保留原件和独立身份核验材料，表格签署不代表科学发布授权。上述本地操作不开放 MCP 写入权限。

## 可重复构建与验收

在项目仓库根目录使用已登记环境。可选依赖版本见 `tools/knowledge-requirements.txt`。下列命令中 ROOT、MODELS、REPORTS 替换为知识目录、模型目录和仓库外的验收目录。已有模型与索引可直接使用。备份时包含原件、integration、incoming 和固定版本模型，保留校验文件。

```console
python tools/audit_knowledge_sources.py ROOT
python tools/build_local_knowledge.py ROOT
python tools/fetch_knowledge_models.py MODELS
python tools/index_knowledge_models.py ROOT MODELS
python tools/train_knowledge_projection.py ROOT REPORTS/projection.json
python tools/evaluate_knowledge.py REPORTS/retrieval.json
python tools/assess_knowledge_resolution.py REPORTS/resolution.json
python tools/assess_knowledge_pairs.py REPORTS/pairs.json
python tools/assess_knowledge_workflows.py REPORTS/workflow-checks.json
python tools/assess_knowledge_transfer.py REPORTS/transfer-checks.json
python tools/assess_knowledge_reactions.py ROOT REPORTS/reaction-checks.json
python tools/export_knowledge_catalogue.py ROOT
python tools/assess_knowledge_integration.py ROOT PORTABLE NEW_REPORTS
```

## 验收状态

本次报告的程序化复核使用命令 python tools/check_knowledge_readiness.py ROOT --full。它只读核对导出物、验收材料、两个任务集合、模型指纹、出版检查、业务上下文及当前版本。去掉 --full 则跳过原件文件逐个复算。清单、检索测试、任务证据或便携调用过期时需重新导出并复测。遇到资料变化应保留旧报告，再生成新版本。完整性检查返回成功仅表示这些文件和测试记录相互对应。查看 review_decisions、open_issues、publication_outcomes 及 outstanding 栏了解未决事项。检查程序没有发布或替真人签署的权限。

训练仅使用可用问题和其指向的原始来源。按目标来源 ID 的 SHA-256 固定分组，避免同一目标跨集合。调参只看开发组，留出组独立评估。题面常含方法名或题名，命中只衡量来源定位。跨任务脚本在本地重新读取资料和真实输出样例，不会提交远程作业，也不衡量语言模型独立推理能力。重新训练前先记录当时的来源快照与评测结果。更新、暂缓或回滚涉及训练来源时，程序保守停用领域投影，需要重新训练。

## 公式、更正和质量问题

- `action=formulas` 先列出原编号的 MathML，再列出其他 JATS 公式。省略 part 或传 0 查全文，正整数查对应序号表格内的表达式。按 `anchor`、`location` 和原件指纹回看。结果仅供阅读，不传入表达式执行器。离线导出见 `math-expressions.jsonl`。
- `tables` 保留原件数值。若 `table.correction_required` 为真，按 `table.replacement_tables` 中的 id、part 和 fingerprint 核对更正版本。例见 paper:PMC6018516 表 11 与 reference:PMC6063197 表 1。核对列名、行名、表注后再计算。作者信息更正不改变数值。版本变化时停止使用失效的映射。
- 导入正式更正时使用 `reference`、关系 `corrects` 和原件 ID。用 `corrected_fingerprint` 绑定版本，`notice_scope` 标注影响范围，`corrected_tables` 逐项记录 original 和 replacement 两个表序号。多来源审读在 `support` 中为每个辅助原件提供 id、fingerprint 和相关的 table_anchors。更新辅助原件后，旧意见需重新核对。
- `quality_alerts` 按版本返回未关闭的问题和证据 ID。业务层把问题放入 conflicting_evidence，保留人工核查要求。报告引用前同时检查出版更正和质量反馈。专家表的“未关闭的质量问题”栏供审阅时查阅，反馈通过独立事件关闭。

## 出版更正和被引论文的告警

原件内的出版关联存入 `jats_notices`，条目、表格和文献查询均可返回。导出文件为 `publication-links.jsonl`。字段 scope 为 article 表示宿主论文元数据，cited_reference 表示参考文献内的关联，unclassified 需查看原文。reference.ordinal 是从 1 开始的引文顺序。通知与后续撤销可能同时存在，不能用单个标记代替当前出版状态。正式更正与被更正版本的关系另存为 `publication_notices`。

- 查询 `paper:PMC13099272 --action citations --offset 35` 时，关注声明位于被引论文的第 36 项记录，指向 10.1039/d0ra09970h。后有撤销关注声明的更正。另查 `paper:PMC13367113 --action citations --offset 50` 的第 51 项。请逐条核对 DOI 和告警范围，避免把引文状态套到宿主论文。
- 查询 `paper:PMC12308409 --action tables --part 4`，根据 replacement_tables 跳转到 `reference:PMC12381744 --action tables --part 1`。更正文件中第一张表印为 4。原表与替代表的首行 TOF 分别为 0.13 和 0.06 s⁻¹。
- 查询 `paper:PMC9348522 --action tables --part 4 --other B97X`。原始值保留。若行带 excluded_by 且 eligible_for_ranking 为 false，不用于拟合、聚合或排名。更正材料用 excluded_table_rows 列出原表的 ordinal、line、anchor。更新原件后需重新确认行指纹。没有标记不构成科学批准。

## 多摘要论文与例外材料

本地阅读时保留论文的 JATS 分类和许可原文。采集程序自动接收的文献类型仍限研究和综述。图形摘要与目录图跳过，作者亮点另标 Highlights。正文摘要优先。手工整理旧批次时需核对所有摘要、正文、PMCID、DOI、出版异常、使用范围和许可。不得把 article-commentary 或 case-report 改写成研究文章以绕过分类。对已登记的同一 ID，通过 update 和上一版指纹更新，不创建重复论文。更新后如领域投影失效，重训并复测。

- 对有疑问的表格，使用 `chem-compute knowledge paper:PMC7753966 --action tables --part 3`，另查 `review:R103`。保持原始表、同口径的单位换算及需核实的实验条件分离。将 quality_alerts 交给业务调用方，用户仍能看见原始资料。
- 对统计口径，使用 `chem-compute knowledge paper:PMC11982020 --action tables --part 4`，另查 `review:R107`。核对原文的模型选择、重复次数和均值后的括号所指，避免把种子间标准差当作新样本置信区间。
- 复核前一版暂缓原因时，保留原始筛查字段。若附有 decision.rationale，应同时展示随后的核查理由。仅有 screen_hold 不是专家结论。

## 后续扩充和复测

到期采集使用 Europe PMC 首次入库日 FIRST_IDATE 做增量筛选，和上次覆盖范围重叠一天。默认每 28 天全量复扫。分页期间冻结查询条件，保存原始响应和校验值。重试时优先补齐未成功的条目，反复失败交人工核对。查阅 quality 中各来源的 through、remaining_pages、pending、review 和 error，区分当期无新增、尚有下一页与请求失败。publication-check 在批量请求失败后缩小批次。查询失败的论文保留未解决状态，last_alerts 单独展示同一版本上次查到的告警。

每次扩充后重新导出并复测。验收程序核对采集配置、采集状态、出版检查、表格和公式文件的摘要。14 组工作流各有原件复核，另有独立样本任务。输出中的 additional_source_check 记录补充依据及其指纹。命令行及 MCP 调用均不签署真人意见。

### 失败续取与文献题录

`chem-compute knowledge --action retry-pending` 仅重试已经保存且校验值一致的待取条目。无待取条目时不请求来源。翻页或下一次空查询保留之前的出版、主题与文献类型告警。非生物电极专题中涉及微生物的标题转入范围复核。对仅存题录及摘要的文献，可按 DOI 和原件指纹登记文字更正。该入口只接受 text 类型，不允许映射数值表。引用优先权的补充须与数值修改分开处理。

### 便携接入复测

在开发环境中把项目源包加入 Python 导入路径。PORTABLE 指向受信任的独立安装目录，NEW_REPORTS 必须为尚未使用的结果目录。先导出当前快照，核实安装版本和知识库路径。脚本核对项目 Skill 与安装副本，比较离线阅读器和 CLI，调用只读 MCP，检查研究任务的资料与异常传播。在临时目录通过 SQLite 备份建立测试副本，仅在副本中测试导入、重复、修订与回滚。运行时避免其他维护写入。需要足以存放完整索引副本的临时磁盘空间。

复测结果应保留 portable-smoke.json、campaign-integration.json、campaign-conflict.json、campaign-formula.json 和 campaign-reaction.json。确认测试命令退出码为零、所有报告属于同一快照后再更新验收清单。任何证据变更都要保留上一版报告，核对文件摘要后重新执行只读检查。不要复用过期验收结论。

仅用于复测的索引、解压目录和恢复演练库只清理本次创建且身份明确的临时副本。保留验收报告和必要摘要即可。工作库、正式备份及尚未完成恢复的批次和回执须保留。

### 完整本机备份

在采集和导出均结束后运行以下命令。ROOT 是统一知识目录，MODELS 是当前使用的检索模型目录，ARCHIVE 为独立的新目录。保留命令返回的 manifest_sha256，另存于可信位置。工具不覆盖现有目录。失败的备份不得用于切换。

```console
python tools/snapshot_knowledge_library.py create ROOT MODELS ARCHIVE
python tools/snapshot_knowledge_library.py verify ARCHIVE
python tools/check_knowledge_readiness.py ARCHIVE/library --full
```

备份包含知识目录原件、采集清单、数据库副本、审读和验收材料、离线模块与固定模型。程序和运行环境另行保留。备份跳过临时锁、字节码和系统缓存文件。核对完整清单和模型指纹后，在隔离进程中将 CHEM_COMPUTE_KNOWLEDGE_ROOT 指向 ARCHIVE/library，CHEM_COMPUTE_KNOWLEDGE_MODELS 指向 ARCHIVE/models，再运行检索与验收。日常使用应还原到另一个工作目录，保留验证过的备份。备份沿用各来源的访问与许可范围。

## 甄别重复来源与独立结果

```console
chem-compute knowledge manual:ase_surface --action duplicates
chem-compute knowledge manual:P14 --action related
chem-compute knowledge "method:LAMMPS.fix gemc" --action compare --other "method:LAMMPS.fix gemc.latest"
chem-compute knowledge review:R99 --action compare --other review:R100
chem-compute knowledge review:R65 --action conflicts
chem-compute knowledge review:R65 --action related
python tools/assess_knowledge_pairs.py REPORTS/pairs.json
```

- 查手册时，同一份内容在排名中占一个位置。按当前筛选范围，匹配到的其他目录记录列在 `content_group.other_records`，可凭编号和版本单独回读。使用普通文件 SHA-256 或压缩包成员 SHA-256，不能把外层压缩包的摘要当作成员摘要。通过 `get` 查询指定编号时保留该记录。许可证、引用方式和适用版本分别核对。
- `duplicates` 联合检索向量候选与跨来源同内容的手册或论文。原向量标签移至 `candidate_verdict`。仅由内容摘要召回时，标签、余弦和标题重叠度为空。现有 `verdict` 给出按证据核对的结果，`identity.left` 和 `identity.right` 保留两侧来源与指纹。名称不同的程序符号、不同的 CP2K 输入章节、不同晶面和不同方向反应式保持独立。共用网页、数据集或论文不能证明两条记录重复。
- 比较相同路径下 LAMMPS 或 BoTorch 不同文档分支时，使用 `identity.channels`、`passage_comparison.equal` 和 `first_difference` 定位首个不同段落。未注明版本的路径标作 `unversioned_path`。移动分支名称不能确定安装版本。段落比较仅覆盖收录的文字和分段，元数据与原件仍须单独核对。
- 指定编号查 `duplicates` 或 `conflicts` 时，查询记录固定在左侧。来源、学科、等级筛选约束左侧，另一条记录的可见状态须与左侧相同。未指定编号时，只要有一侧满足筛选即列出该对一次，匹配侧在左。按 `next_offset` 继续。用 `fingerprint` 和 `other_fingerprint` 核实两侧版本。比较结果显示 `left_conditions` 和 `right_conditions`，允许计算时 `right_minus_left` 为右值减左值。空值不代表零。
- `related` 返回查询时核对的双向关系。原件内容摘要相同记为 `same_content`。两条审阅笔记绑定的当前文献可查、原始 DOI 对应其中一份文献、结果位置、体系和物理量一致时，记录为 `shared_reported_result`。例如 R64 和 R65 指向同一原始数值，零点能口径仍有分歧。保留两条记录，避免当作两次独立验证。是否采用该数值须回查原文、脚注和更正。
- 复测工具独立枚举当前版本、同族量和内容摘要。完整库逐个读取同内容原件和压缩成员。只读包用与检索复测相同的隔离环境运行 `python -B -S tools/assess_knowledge_pairs.py REPORTS/pairs-offline.json --offline`，核对索引和关联，不声称核验原文件。两份报告中的 `checks` 应相同。任何候选都不会自动删除、合并或获得审批。

## 方法名、反应方向和原文段落

以下查询使用默认的混合检索。在没有神经模型的只读包中也可使用。工作流追问优先遵守明确的方法名和反应条件。用选定记录追问时仍按传入的记录和版本核对。

```console
chem-compute knowledge "读结构时 ase.io.read 的参数是什么" --kind method
chem-compute knowledge "LAMMPS fix nvt" --kind method
chem-compute knowledge "CP2K EPS_SCF" --kind method --limit 2
chem-compute knowledge "CP2K FORCE_EVAL.DFT.SCF.EPS_SCF" --kind method
chem-compute knowledge "比较铜(111)表面 *NO2 解离路径与独立结构参照" --kind review
chem-compute knowledge "FeC26N4(001) 生成 OH* 的结构参照"
```

方法查询返回 `mode=method_reference` 时，按大小写匹配已收录的完整 API 名称或指定的 LAMMPS 命令名。检索 VASP 和 CP2K 关键词时选 `kind=method` 并写出程序名。CP2K 的同名末级关键词可能分布在不同段落，按完整路径选择。查看 `method_filter.counts`、`ambiguous` 和 `missing`，按 `next_offset` 翻页。空结果仅说明当前筛选条件下没有对应条目。输入应使用手册命令名，不能把整行模拟脚本当作命令名。

明确指定一个晶面、一个带相态的物种以及解离或单一产物时，`mode=reaction_role` 限制候选的反应方向。解离要求单个初态分子产生至少两个独立吸附片段，且元素计数相符。单一产物按产物侧非空位物种匹配，保留反应物侧带符号的参照项。OH*、OH*OH* 和 OH* + OH* 有不同含义。指定各项系数或多种产物时请写完整反应式。用 `kind=reaction` 只取原反应，用 `kind=review` 只取主证据版本吻合的审阅笔记。全部类型中笔记排在原反应前。根据 `primary_reaction.id` 和 `fingerprint` 判断是否指向同一证据，不能把笔记再计作一次测量。反应方向匹配无法证明机理、动力学或能量可比性。

英文提问未被直接命中时，系统可从笔记绑定的原文段落召回候选。返回的 `source_match` 给出原件记录号、版本、段落、定位、文本摘要值和匹配词。核查引用时仍应通过 `trace` 回读原文。词项相邻不能证明结论，审阅笔记也不能替代原文引述。

### 如何复测

在仓库外保存报告。常规环境下运行 `tools/assess_knowledge_resolution.py`，设置好 `CHEM_COMPUTE_KNOWLEDGE_ROOT` 并使用已登记的 Python 环境。测离线包时从仓库根目录启动独立进程，将该进程的 `PYTHONPATH` 及 `CHEM_COMPUTE_KNOWLEDGE_ROOT` 都指向已校验并准备好的可信只读包，用 `python -B -S tools/assess_knowledge_resolution.py REPORTS/resolution-offline.json --offline`。

- 第 63 版的 94 道开发题用于定位错误。另 85 道迁移题包括从 11 个方法来源各抽 5 个新条目、12 道已有反应的不同写法、10 道概念问题和 8 道无匹配反例。方法条目排除开发题目标，按 `SHA256("63-transfer-" + id)` 升序取前五。迁移题含重复科学对象，不能当作独立专家盲测。报告分开记录正例的首位和前五命中率、反例留空数、题集哈希及库版本。
- 工具逐条验证返回版本和关联原文。明确的方法或反应方向检索还检查跨页记录数和重复项。题目失效时应先核实变更原因，保留原报告和题集后再修订。
- 旧版 22 题中的 EDIFFG 别名 `method:EDIFFG` 应为 `method:VASP.EDIFFG`。第 63 版历史报告仍为首位 20 题，按修正后的目标复测为 21 题。两种口径均有 22 题进入前五。该分差来自修正目标编号。评测现在会先检查所有目标是否存在、可见、符合类型。

## 反应式和多套参照的检索

用带引号的完整反应式查询，星号表示空位或吸附态，(g) 表示气相。CLI、Python 和 MCP 共用相同的检索行为。

```console
chem-compute knowledge "Cu(111) NO(g) + * → NO*" --kind reaction
chem-compute knowledge "Cu(111) NO2* + * -> NO* + O*" --kind reaction
chem-compute knowledge "FeC26N4 (001) H2O(g) - H2(g) + * -> O*" --kind reaction --limit 20 --offset 20
```

- 完整反应式优先按结构化字段匹配，返回 mode=structured。保留反应方向、两侧带符号系数、相态与空位数。同侧各项可调换顺序，系数支持 0.5 或 1/2。等号、可逆箭头、带电物种和复杂分组不属于当前反应式语法。不要删去电荷去匹配中性分子。没有同方向结果时保留空结果，不把逆反应能量改号后返回。
- 物种名按原始符号区分大小写、原子顺序和相态。例如 CO 与 Co、OH* 与 HO*、OH*OH* 与 OH* + OH* 各有不同含义。仅零系数的项不参与匹配。零系数的原始记录和结构引用仍可回查。单金属晶面如 Cu(111) 不匹配合金。复杂表面可用库中完整组成和终止标识。常见中文分子名及中英文分子吸附查询可在 kind=reaction 下使用。明确要求分子吸附时核对气相到同种吸附物的单分子记录。需要解离吸附或其他标准态时应给出明确反应式。
- reaction_filter 回显识别的约束。reaction_selection 对所有分页候选按来源、引擎、方法和能量参照统计。matching_records 为当前条件下的总记录数。用 next_offset 取后续页。候选依稳定 ID 排序，排序不表示能量或证据等级。没有唯一有效记录时需要用户或研究人员确认目标条件。
- image endpoints 只比较同一路径的首末帧。signed coefficients 以原始结构和有符号系数计量。single multi-adsorbate cell 另核对同一晶胞中吸附物的数量。对同体系同反应式但能量参照不同的记录，compare 返回 different_reference_basis，right_minus_left 为空。opposite_signs 仅提示报告值方向不一致，不能证明同一物理量存在矛盾。
- 研究任务的 background_evidence 保留 reaction_context，传递结构 ID、参照与匹配分组。conflicting_evidence 会提示参照不一致。它们均不能替代任务输入、运行结果或专家意见。反应核对报告 reaction-checks.json 包含原始计量核查、全标题回查、路径与吸附结构复算及多方法对照。


## 按字段复核数值

需要抄录多个数值时，先明确记录、参照、列名、单位、原始顺序和允许的缺失项。通过 `fields` 获取可引用的原始值。结果保留原查询的 `hits`、告警和更正关系。默认读取单条记录，反应式用 `other=reaction`，表格与引文用 `other=tables` 或 `other=citations`。表号与引文号从 1 开始，正文片段 part 从 0 开始。表格和反应可分页读取。

```console
chem-compute knowledge "Ni(111) NO2* + * -> NO* + O*" --action fields --other reaction
chem-compute knowledge paper:PMC12056662 --action fields --other tables --part 1 --limit 2
chem-compute knowledge paper:PMC13099272 --action fields --other citations --part 36
```

每个字段包含来源 ID、版本指纹、来源内的位置、原始值和 field_id。表格保留列头路径、行键、行指纹及勘误限制。原文数字只作定位线索，text_span 可能是图号、指数或化学式片段。派生计数单独标注。超过 160 个字段时会标记 fields_truncated，此时需减小分页规模，检查原始记录。缺少值时保留未知。数值的量纲、物理定义、印刷舍入和勘误仍需另行核对。

下例展示程序先约定输出字段，再从模型或使用者选出的 ID 取值。Python 调用时只使用服务新查到的可信响应。要求条件由调用方给定。找不到对应的字段、单位不符、勘误明确弃用或版本已变更时停止填数。unit_after 只检查正文中数字后紧跟的指定文本，不做单位换算。若不传 expected，只回读原始字段，保留禁用标志供追溯。

```python
from chem_compute_knowledge.local_library import search_library
from chem_compute_knowledge.library_fields import resolve_fields

page = search_library("paper:PMC12056662", action="fields", other="tables", part=1, limit=2)
chosen = next(x["field_id"] for x in page["fields"] if x["path"] == "table/1/row/2/column/4")
bound = resolve_fields(page, [chosen], expected=[{"row_key": "O", "header": ["1", "Current, nA"]}])
print(bound[0]["value"])
```

同一问题含多个量时逐个绑定。不可把选择器 ID 自身当作测量值。只凭字段能定位不能证明它适合该问题，仍要核查原文语义。此接口不授予计算、科学确认或发布权限。

### 在读取时按要求核对

Python 的 search_library 与 MCP 的 literature_local_search 在 action=fields 时接受相同的 requirements 数组。CLI 使用 --requirements 传 JSON。每次可以按提问顺序指定 1 至 32 项，每项中的条件须同时成立。保留原始字段、表注、版本、替换表和质量告警。以下 PowerShell 示例读取名次和压力。

```powershell
chem-compute knowledge paper:PMC6018516 --action fields --other tables --part 11 --limit 1 --requirements '[{"row":1,"header":["MN15"]}]'
chem-compute knowledge paper:PMC13667058 --action fields --other get --requirements '[{"unit_after":"atm"},{"unit_after":"atm","text_before":"K and"}]'
```

| 要核对的对象 | 条件 |
|---|---|
| 已知来源、字段或参照 | id、path、basis、role。可加 field_id 校验同一响应中的候选，不能用模型生成的数值代替候选 |
| 表格 | row 是从 1 起算的原表数据行号。row_key 匹配行首文本。header 为完整有序列头数组。按更正记录的 id 和 part 另取替换表，并再次核实行键 |
| 曲线 | name、unit 和 reference 按原文精确匹配，还应区分轴索引和 minimum、maximum |
| 正文 | text_before 和 text_after 检查紧邻数字的字面后缀与前缀，忽略与数字之间的空白。unit_after 要求原文字面单位，并检查常见的指数、乘除和连续单位。均不推断单位、换算单位或解释语义 |
| 引文 | scope 与 relation 约束声明对象和出版关系，另查后续更正 |

selection 与输入一一对应。unique 表示唯一定位，field 包含原值和出处，仍需审阅原文和限制。第二个示例中有两处 atm，第一项为 ambiguous。增加上下文后可定位到 Green–Kubo 条件，仍需读原段核对。重复值不去重。

没有对应字段时返回 missing。匹配不止一处为 ambiguous。当前页无法排除其他候选或字段清单被截断时返回 incomplete，按 next_offset 分页或缩小到具体记录、表行和列头。若指定 field_id 不在本次结果中，返回 unknown_field_id。候选与要求不符返回 mismatch。被出版更正明确排除的行返回 excluded。这些状态均不提供选定值。重新查询时保留原来约定的条件，避免拿相邻列、相似单位或另一构型代替。

## 资料检索和选定记录追问

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

CLI 使用 `--requirements` 传 JSON 数组，MCP 的 `literature_local_search` 和库函数直接接收数组。每次 1 至 12 项，顺序保留。同一记录可定位多个不同段落。提交前可从搜索结果构造选择。

```python
pin = dict(record_id=hit["id"], fingerprint=hit["fingerprint"], part=hit["part"])
response = search_library(skill, action="workflow", other=question, requirements=[pin])
```

默认混合模式先处理明确的已选记录，再识别适用的问句特征。版本、可见性、种类、来源、学科、等级、软件和段落先于分页检查，任一无效整批拒绝。错误应提示重新选取。记录身份核对不能代替适用性判断。反应的 `context_warning` 提醒复核条件，未触发也不保证相容。单条证据与复算结果均不授权执行或发布。

特征检索在 `task_search.criteria` 中列出应用过的条件，按记录 ID 稳定分页。仅按特征发现的样本不能视为问题所指对象。多种参照、单位、晶面和方法要分开核实。通过审读关系命中的关键词来自笔记，须按 `match_details.trace_query` 回查原文。曲线方向按原始行差分，标称步长和时长只取同段候选，Gaussian 行号从 1 开始。缺少特征不能推断原件不存在。见 [维护步骤](../../../references/maintenance.md)。

## 按轨迹帧和模拟步号核对数据

默认混合检索在带帧定位的硅压缩轨迹和碳势训练样本中查找明确编号。亦可用 workflow 与 other 传入问题。示例为 `chem-compute knowledge "硅压缩第151帧第150000步" --kind case` 和 `chem-compute knowledge "碳势训练第824帧预测值" --kind diagnostic`。帧号与模拟步号均按资料标注。两者同时提供时取交集。范围查询、帧数和未标明索引的计数不作单帧查询。结果给出 命中段落和原始索引，须检查来源、版本与入口条件。

硅轨迹复核从作者的 Git 标签读取 ExtXYZ，以后续提交提供的 LAMMPS 日志核对。压缩使用日志中记载的 MLIP 设置，参考晶体的优化另用 GAP-18。比较同一步的重复输出时只忽略重新计时的 CPU 列。利用晶胞边长和瞬时体积打印精度验证顺序。平均温压为每 100 步取样共 10 次的窗口读数，首步留空。参见 [LAMMPS 单位](https://docs.lammps.org/units.html) 和 [时间平均](https://docs.lammps.org/fix_ave_time.html)。

## 从 Zacros 输入核对机理步骤

以 Ni(111) 上的甲醛脱附为例，在默认混合检索中运行 `chem-compute knowledge "Zacros Ni(111) R41" --kind diagnostic`，或在离线阅读器中运行 `python -B -S search.py "Zacros Ni(111) R41" --kind diagnostic --json`。工作流用 `chem-compute knowledge chem-reaction-kinetics --action workflow --other "Zacros Ni(111) R41" --kind diagnostic`。指定引擎和步骤，也可略去晶面。仅支持完整输入 `Zacros [表面] R编号`，其中表面由化学式和三或四位晶面组成，保留元素符号大小写。其他自然语言按常规检索。空结果表示没有符合范围的位置。

程序按当前版本的 `conditions.surface`、引擎与段落定位符精确查找，保留符合条件的多个来源。在阅读界面显示 `mechanism_filter`、`matching_records`、`next_offset` 和 `diagnostic_only`。步骤号只在所属机理内有意义。先用标识、指纹和段号固定来源，再由 `review:R117` 与 `review:R118` 的 `trace` 回查原文。通过 `--action fields` 取 `diagnostic:ni111-zacros` 的 `json/summary/R41/printed_eV` 与 `json/summary/R41/from_inputs_eV`，保留来源定义。该查询不会把机理记录补入缺少同级三份电子总能的吸附反应。

用项目开发解释器执行 `python tools/assess_knowledge_zacros.py "<库>/incoming/ni111" "<库>/incoming/nickel-zacros-20261213" "<新目录>/nickel.json"`。输出文件必须尚不存在。按指纹复核[作者压缩包](https://github.com/plozanore/DFT_-_kMC_CO2_-_H2_Ni_111)、[接收稿](https://diposit.ub.edu/items/29df50d4-347b-4df9-92aa-ba9fc6dc9e98)和[补表](https://doi.org/10.1021/acscatal.0c01599.s001)。复算限于该版本的 41 个化学步骤。四组条件共用能量参数。扩散不按相同物种直接相消。早期构型与新版坐标一致时仍须核对选择性动力学标记。结构和机理输入的来源相同，不能按独立实验计数。

`isolated_eV` 仅计算气相与单体项。`single_pair_eV` 假设同侧两种表面分子出现时只加一次相应配对项。多个拓扑参数须先核对为相同值。该假设没有处理局域构型下全部邻居和图嵌入次数，不用于判定论文正误。形成能按表中方向带符号相加，保留分子计数及气相位置。按 S4 的参照集将 H₂、CH₄、H₂O 气体置零。显示精度按末位半个单位取闭区间。相容只能说明区间重叠。

### 共用参数的联合复核

单行相容不保证所有反应能同时由一组参数解释。用与上一步相同的源文件和开发解释器运行下列只读复核。需要 SciPy，本次使用 1.18.0。结果写入库外的新文件。

```console
python tools/assess_knowledge_zacros_joint.py --originals "<库>/incoming/ni111" "<库>/incoming/nickel-zacros-20261213" "<新目录>/joint.json"
```

如只有第 63 版读包，可在开发环境用 `python tools/assess_knowledge_zacros_joint.py --reader "<读包>/review/nickel.json" "<新目录>/joint.json"`。工具先校验派生记录的 SHA-256。该方式只能重放已提取的参数，不能复核原稿和压缩包。

先测试表 2 自身。再分别加入补表 S3 或四种工况的共同输入，列出单行区间不相交的步骤，对其余步骤作联合检查。假设每个物种只有一个共用能量，未计局域环境或相互作用。每行以末位半单位为半宽，三个已指定的零参照在加入外部参数时保持精确零。求能同时覆盖所有约束的最小半宽倍数。倍数至多为 1 才能用这一舍入假设解释。求解器给出候选解后，用有理数核对所有不等式及证明最小值的线性组合。输出中的 `witness_eV` 仅用于检验可行性，不得作为计算输入或科研标签。

|约束范围|步数|最小半宽倍数|舍入假设下同时相容|
|---|---:|---:|---|
|表 2 自身|41|2/3|是|
|加 S3，暂不计 R2、R41|39|1|仅在边界|
|加输入，暂不计逐行不符的 7 步|34|23/22|否|
|在上行基础上再暂不计 R10|33|1|仅在边界|
|在 34 步基础上再暂不计 R38|33|36/35|否|

以最后一组输入中的共用水吸附态为例。表 2 的 R10 与其余输入要求 H₂O* 的能量恰为 −0.1945 eV。R38 与气相零参照则要求它位于 [−0.1955, −0.1950] eV。两区间相距 0.0005 eV。单行检查仍都会通过。R10 和 R38 至少有一行需要放宽假设才能消除这对约束的冲突。暂不计 R38 时还有涉及 R10、R35、R39 的组合不符。移去单行仅作敏感性分析，不能由此断定 R10 有误。继续核查未舍入参数、构型和能量口径。保留原表、输入和未结事件 `ni111-table2-20261213`。

## 电解效率的原始证据与图读数

对 NHPI 单催化、Ru₃O 单催化和联用条件，分别按底物、催化剂组成、施加电位、时长匹配。复核前读 `review:R115` 的版本差异和 `review:R119` 的计算依据。先比较原文与更正，再查两版补充材料和原始峰面积。印刷值、图像读数、条件推算分开保存。

```console
chem-compute knowledge review:R119 --action trace --limit 20
chem-compute knowledge diagnostic:nhpi-gcms --action fields --other get
python tools/assess_knowledge_electrolysis.py ORIGINAL_SI_PDF CORRECTED_SI_PDF NEW_JSON
```

最后一条用 PyMuPDF 和 NumPy 复算。已验证 PyMuPDF 1.28.2 与 NumPy 2.5.5。仅接受工具中固定指纹的两份 PDF，输出路径须为新文件。用 S27、S28 的电荷曲线终点和电流曲线积分交叉核实。两种读数来自同一次电解。按 S30、S31、S34、S35 核对电子数、体积、校正比、标准加入法、四次分析均值及样本标准差。假设固定电荷计算的效率标准差以百分点表示。不能用四次分析估计四次独立电解的变异。

字段如 `json/correction/conditions/NHPI/fe_s4_percent` 与 `json/correction/conditions/NHPI/fe_s2_amount_percent` 对应同一图示电荷下两种产物量假设。引用时附版本、条件、图表号、单位和质量警示。图像估读及单次打印舍入区间无法裁决标定规则、原始体积或真实不确定度。未经审核不得改写 FE。

## SCF 补表核查与历次补证

先查 `quality` 中原始事件和 `evidence_chain`，沿每项的 `id` 与 `fingerprint` 回到当时的来源。相同问题后续有了新证据时，`followup` 显示最近进展，先前仍有效的证据通过 `quality_alerts[].linked_events` 继续关联。换版或暂缓会使旧指纹标记为 `stale`。当前问题关闭后，活动提醒消失，历史仍可查。

```console
chem-compute knowledge scf-nonsinglets-20261213 --action quality
chem-compute knowledge review:R124 --action trace --limit 20
chem-compute knowledge review:R124 --action trace --offset 20 --limit 20
chem-compute knowledge diagnostic:scf-projections --action fields --requirements '[{"path":"json/comparisons/26/printed_main"},{"path":"json/comparisons/26/recalculated"},{"path":"json/comparisons/26/delta"}]'
```

[原论文](https://doi.org/10.1021/acs.jctc.8b01089)的表 1 和补表按方法名称匹配。每个字段的 `basis` 同时说明基组、方法、自旋、补表、分母与统计量。示例字段对应 S6 的 HUCKEL 最小投影，差值按补表复算值减主表印刷值，量纲为 1。版本相同的 91 个字段包含 72 个差值、8 项差异的 16 个来源值以及 3 项计数。字段位置只在对应版本有效。

在有原始附件的完整库中，用安装了 pypdf 和 PyMuPDF 的 Python 3.12 或以上版本重放。以下从仓库根目录执行，ROOT 指向知识库。输出使用新文件名。

```console
python tools/assess_knowledge_scf.py ROOT/incoming/scf-tables-20261213/ct8b01089_si_001.pdf ROOT/incoming/pmc-acs-20261213/ct8b01089_si_003.zip ROOT/incoming/pmc-acs-20261213/PMC6727215.xml check-scf.json
```

复算先核实三个原件的 SHA-256。两种 PDF 读取方式按页、行和列核对。按几何输入的电荷、多重度和作者排除规则分组，按分子名和出现次数与每张补表匹配。统计时保留精确的有理数。两处各允许半个末位单位，绝对差超过 0.001 时标出。差异不能确定责任、原始标记或正确的修复方式。

## 更正前后的公式

给旧版完整库补建索引时，先备份，在独立副本执行 `python tools/export_knowledge_catalogue.py ROOT --sync-formulas`。重新导出后应重做验收、文件摘要和只读分发包。未补建时 `jats_indexed` 为假。原来每篇文章的 MathML 编号和锚点保持原样。全文结果按索引顺序分页，不能用序号代替印刷编号。

普通上下标用 `_{...}` 和 `^{...}` 标记，`scripted_text` 仅展示原有标记。图片、TeX、无法展开的字符标为 `read_source`。更正正文中含有上下标、反应箭头与末尾式号的独立段落会标为 `candidate_only`。这类识别有遗漏和误报的可能。回看原文，核对作者实际更正的范围。

对有明确版本关系的文章，非 MathML 索引内两端均只出现一次的相同标签可以形成 `formula_candidates`。使用其中的 `query_args` 请求另一版本，再比对 `fingerprint` 和 `anchor`。候选不自动替换原文。无候选时仍须检查出版通知。

以[原文](https://doi.org/10.1039/d1ra00845e)和[作者更正](https://doi.org/10.1039/d1ra90108g)为例，在程序仓库执行以下命令。最后一行使用完整库的两个指定版本原件，结果写入新文件。

```console
chem-compute knowledge paper:PMC8695343 --action formulas --offset 2 --limit 2
chem-compute knowledge reference:PMC9033082 --action formulas
chem-compute knowledge review:R125 --action trace
python tools/assess_knowledge_iodate.py ORIGINAL_XML CORRECTION_XML NEW_JSON
```

式号（3）、（4）在更正中对应第 1、2 个候选。按上下标核查分子计量和形式电子数，计入配位水。原文段落的扁平文本会把式号和系数拼接，不适合直接读取。守恒不能证明机理或实测电子转移数。

## 动力学约束与扰动检索

混合检索中，对正逆速率的热力学约束和速率控制度扰动，分别识别标题中明确涉及的主题。返回的 `kinetic_focus` 可为 `detailed_balance` 或 `rate_control`。检索先按状态、学科、来源和证据级别筛选，再按主题补入标题相符的审阅笔记。使用唯一编号回查时按原编号读取。不同约束仍需结合状态定义和外部驱动核对。

### 在 14 个工作流中查找审阅笔记

使用 `action=workflow`，将 Skill 名放在 `query`，把原问题放入 `other`。混合检索可接收最多 40 个空格分隔的词，总长上限为 240 字符。纯词法检索保留 12 词上限。默认混合检索及 `kind=review` 均能识别中英文概念组合。候选的 `review_focus` 记录匹配主题。仅靠主题标题找回的候选会标为 `match=review_heading`，无需安装模型。编号、明确的参数名、原文请求和词法模式保留原有查询路径。命中标题不能证明推论，也不能替代专家确认。

| 用户想查的内容 | 如何复查 |
| --- | --- |
| 覆盖度不变能否推出热力学平衡 | 用 `detailed_balance` 匹配的笔记回查状态与通量条件。查引用文献可指定 `kind=paper`。 |
| 覆盖度是否改变表观 Tafel 斜率 | 对 `coverage_kinetics` 命中项核对电位范围和覆盖度假设。 |
| VASP 电子收敛是否足以判断结构优化结束 | 分开核对 `ionic_relaxation` 和 `electronic_scf`，保留实际输出和终止信息。 |
| 多个产物的法拉第效率总和异常 | 从 `faradaic_charge` 的证据逐项复算。涉及具体实验时回查原始方法、样本与更正。 |

对命中条目调用 `action=trace`，核对版本、定位和未解决问题。重放安装版检查可运行 `tools/assess_knowledge_integration.py`，它会同时验证 14 项无指定编号的提问、4 道易混问题和 1 个查论文的对照请求。
