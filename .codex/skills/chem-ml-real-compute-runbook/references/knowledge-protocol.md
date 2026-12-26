# 用氮还原计算训练回归模型时如何处理未收敛构型

## 如何开始

按[项目知识库](../../chem-knowledge/SKILL.md)定位含索引的 `assets/chemexpert-73`，进入该目录后用共享 Python 做只读检索。若当前工作树仅有 `INDEX_ONLY`，通过 `codex-ops` 的 `codex_ops_list_skills` 定位已登记的共享资料。索引缺失时先查本技能的 [decisions](decisions.md) 和 [cases](cases.md)，记录尚未复核的来源。

原始案例为 `diagnostic:nrr-8616edf37904d431a893`。关联审阅记录为 `review:R15`、`review:R23`、`review:R30`、`review:R107`、`review:R112`、`review:R113`、`review:R114`、`review:R76`。用 `action=get` 逐一读取，需要原文时沿 `links` 取源文件，按 `part` 回读，保留指纹和版本。若来源已变更，重新计算依赖量并记录差异。

## 按当前任务查证

对照问题是“已收敛记录能否混用能量分解字段作为训练标签？”。下面使用存档算例的检索条件。换成当前任务的文件名、体系或论文关键词后，再核对首个候选和其他同名记录。

```console
python3 -B search.py --mode lexical --action workflow chem-ml-real-compute-runbook --kind case --other "Ir_211 NH2 -0.25V 03" --json
python3 -B search.py --mode lexical --action get case:nrr-000941a4bd231f851ac9 --json
python3 -B search.py --mode lexical --action get diagnostic:nrr-8616edf37904d431a893 --json
python3 -B guide.py --extract case:nrr-000941a4bd231f851ac9
python3 -B guide.py --read ML01
```

随 `other` 返回的 `hits` 来自这次检索。用实际命中的 ID、版本和定位回读来源。空页保留缺口，不得用默认示例补位。此算例的核对结果如下。

`case:nrr-000941a4bd231f851ac9`（修订 0，`ACS_NRR.json` 偏移 62983600）的 Ir_211 记录标记为已收敛。字段摘录中 `final_energy` 与 `current_energy` 相同。[ML01](decisions.md) 记录的 `Ecomp_energy` 与终态能量不同，摘录未包含该分解字段，复核原值需读取同一原始对象。保留原始单位 `H` 与偏压 `-0.25`，核对势标和参照后再分组。另一个 Ag_111 诊断样本标记为未收敛，`final_energy` 是字符串 `"None"`，不能用非空的当前能填补终态标签。

## 从笔记回到来源

对相关的审阅记录执行返回的 `trace_query`。检查 `review.review_flags` 和 `issues`，按 `next_offset` 读完相关段落及表行。用命中的 `query_args` 核实原句或单元格，分别标出原文、转写、复算与判断。笔记的 `quote_origin=review_note` 只能引用为审阅意见。遇到 `link_only` 时保留未绑定版本的说明。缺直接依据时报告证据缺口。

分别记录数据划分次数、各划分内的训练次数、随机种子和聚合层级。把数据泄漏造成的偏差风险同已测得的分数变化分开，缺独立对照时勿断言偏差方向和大小。

拟答时将直接用到的 1 至 12 个 `location_id` 放入同一条 `trace` 请求的 `requirements` 数组项，填写 `location_ids`、`question`、`answer`。跨页可合查，换版后重取。查表另用 `readings` 指明位置、行名、完整表头、分量及拟报数值。需要差值或有符号百分数时用 `calculation` 复算。数值只核对显式申报项。位置无效时撤回该引文。逐条检查 `findings` 和 `source_flags`，核实后再引用。未触发提示不能证明结论成立。

## 检验步骤

先从实际材料中找到明确的依据，再应用下面的核对步骤。若所有候选段落都缺少所问的对象或关系，按题面要求直接返回证据不足，不挑最接近的一条拼凑答案。检查流程、题面和自身常识均不能替代来源。引用时只摘包含关键判断的连续短语，若有字数上限，逐字核对，去掉无关分句。比较题先说明是否可以直接等同。对于仍需换算或补证的情况，明确写出不能直接比较的原因。

先查拆分和预处理的先后顺序。若全部样本共同参与拟合预处理，则保留集不再独立，评估有偏乐观的风险。不能从泄漏本身推出分数一定升高。说明哪些步骤需要在训练折内拟合，并给出复测方法。

1. 定义预测任务、单位和部署分布。按母结构、吸附物、偏压序列与计算来源建组。筛除目标缺失、来源未收敛和标签单位不明的记录。

2. 先锁定外部留出组，再在训练组内做嵌套交叉验证。归一化、特征筛选、阈值和早停均在相应训练折拟合。检查同源帧跨折泄漏。

3. 报告简单基线和按体系分组的 MAE、最大误差、置信区间覆盖率。势函数还须分开检查能量、力、应力与外推构型稳定性。

4. 按骨架、聚类及目标应用的拆分分别报告分布内外误差。核对相关系数的样本单位，分别列出跨模型的表现相关性和各模型的预测指标。

5. 分别记录数据划分和训练随机种子。只在验证集选模型，测试集用于最终评价。检查报告的是各次训练的标准差、标准误还是对样本重抽样的区间。换划分与换种子的波动分开报告。

## 机器学习势误差复算

开放问句可设 `subject=机器学习势`。若返回 `match=partial`，先核实命中词与数据拆分，再定位原始误差列。对同一测试集分别读取 `json/metrics/cell_divided_by_atoms_eV/rmse`（eV/atom）及 `json/metrics/cell_divided_by_sqrt_atoms_eV/rmse`（eV）。逐构型除以 N 与除以 √N 分别计算，不能只给一种结果换单位标签。力的分量与向量也要分别列明，二者的单位相同。

用 `action=get` 查 `diagnostic:gap17-overlap`，沿 links 读取原始拆分、排除后的子集和算法。用 `action=compare` 比较 `case:gap17-test` 与 `case:gap17-notebook`。不同预测文件需要另行确认。用 `action=fields` 和 `requirements=[{"path":"json/metrics/cell_eV/rmse","unit":"eV"}]` 读取原始测试集每胞误差，排除跨集重复后读 `case:gap17-filtered` 的 `json/after_exclusion/metrics/cell_eV/rmse`。保留输出的 source_sha256、口径和版本。硅体系另查 `case:gap18-si-trajectory`，不得将体积直接换算成压力。

先固定结构分割、参考方法、模型版本和预测文件的校验值。对齐构型序号、原子顺序、力分量和单位，再汇总指标。若模型权重或预测标签不同，保留两套结果和版本差异。同样的构型数不足以认定预测相同。

- 能量残差取参考值减预测值。分别报告每胞残差、逐胞除以原子数 N 的残差以及逐胞除以 √N 的缩放残差。每项先变换单个残差再计算 MAE、RMSE，写明每胞或每原子的加权规则。√N 缩放不能标为通常的每原子误差。
- 力误差按全部 3N 个分量和按 N 个残差向量的模分别统计。相同原子掩码、等权三维数据下，向量 RMSE 等于分量 RMSE 的 √3 倍。MAE 不满足这个恒等式。发现分量缺失或原子重排时，先恢复对应关系。
- 复核 `review:R23` 的公开示例时，在上述知识库目录执行 `python3 -B guide.py --replay ML04`，核对跨集重复帧及剔除后的误差。该存档中 450 个测试帧有 3 个与训练集重复，剔除后剩 447 帧。若有[剑桥数据](https://doi.org/10.17863/CAM.7453)的 `E_F_tests` 目录，按 [ML04](decisions.md) 对照 `train_das` 和 `test_das` 的原子顺序、晶胞、周期边界及坐标，另查对称等价、近重复和同一轨迹跨组泄漏。仅有存档预测时，报告为存档重算，列出参考能量、力和行号核验结果。不得据此声称完成了重新训练或复现另一组预测。

## 证据不足时

中间步能量不能填补最终标签。未见体系超出训练覆盖或不确定度失准时，输出待补采区域。

列出可改变判断的缺失数据与最小验证步骤。遇到互斥数据时，用 `action=compare` 比较两个记录，分别报告单位、适用条件、版本与无法对齐的字段。需要真人意见时保留未决状态。

## 交付与复查

至少交付排除账本、组划分、特征拟合范围、种子与版本、留出指标和外推失败例。每个结论注明来源、推导或复算、适用范围及反例。把原始数值和派生量分栏，保留单位与未舍入的中间值。运行结果需有本次任务的实际输出。库内示例只提供背景。

## 数值与出处

按拆分方法、数据域和评估指标逐个绑定数值，保留近似符号与相关系数类型。不能用同一拆分的表现替代域外检验。

按题面列出所需字段、单位和顺序。支持 action=fields 的版本可用 other=get 查记录，other=reaction 查反应，other=tables 或 citations 配合 part 查表号或引文序号。引用每项的 field_id、记录版本和位置，核对原始值后再换算。text_span 只是文本片段。标记 excluded_by 的单元格不参与排名。无匹配证据时保留未知。

用 requirements 按提问顺序核对字段。摘要出现多个百分数时，应把指标原文与单位写入同一要求，例如 `{"text_before":"(ROC-AUC) by","unit_after":"%"}`。再按独立文本片段定位比较模型数和数据集数，报告适用的测试拆分。

逐项查看 selection。仅 unique 返回选定字段。遇到 ambiguous 或 incomplete，补齐条件或分页重查。其余未匹配项留空，保留原文、更正和质量告警。

核对文字引文时，先用 `action=evidence` 配合 `other=search` 读取当前问题的候选段落。需要原文时，沿 `review_sources` 找原件，用记录 ID 和 `part` 回读。仅有链接、版本改变或来源不可用时保留疑点。先判断段落是否直接支持所问对象、条件与关系，证据不足就说明缺少什么。

有直接依据时，优先从 `spans` 选完整保留限定条件的短句。以相同查询和分页提交 `requirements`，每项给出 `span_id` 或 `passage_id` 与 `quote`，重复短语补上从零开始的 `start`。可带 `min_chars`、`max_chars` 和拟答 `answer`。用返回的 `citation.text`，不手抄或拼接。逐项处理 `needs_review` 的警示。即使 `located` 也只说明定位成功，须再查原文、单位、统计量和符号。部分匹配或仅有审阅笔记时不能据此断言原文支持结论。

审查更正时，先读 citation.review_flags 和 publication_notices。对有数值表映射的记录，沿 comparison_queries 用 `action=corrections` 读取原表和更正表。按行名与完整表头配对。表头不同须先核对单位和对象，再明确指定 replacement_header。仅有一侧、重复标签或合并单元格需另查原件。不得只引用已被更正的原值，也不能用署名更正推断数值失效。

统计量要注明重复的对象和划分。跨随机种子的标准差不能替代新样本的预测区间。检查泄漏时先在各训练折内部拟合，再比较独立测试表现。

### 选定资料后继续核查

用 `action=workflow`、本 Skill 名和 `other` 中的原问题检索。遇到 `examples_only`，先报告筛选条件、候选数与缺少的标识。候选排序不表示可信度。核实原资料后，使用同一动作和问题，把选定记录原样填进 `requirements`。每项用 `record_id` 对应命中的 `id`，带上 `fingerprint` 和从零开始的 `part`。多类证据合查用 `kind=all`。逐页取完选定项。版本或定位失效时重新核对，不能自动替换。

按数据源和原始单位区分 final_energy、current_energy 与 Ecomp_energy。逐条核对收敛状态、结构和标签定义，拒绝未收敛条目进入能量训练集。

## 碳势版本不同怎样查

用 `kind=diagnostic` 搜索“碳势训练第824帧预测值”，再读 review:R116。先在相同拆分上核对原子数、参考能、坐标、边界与顺序。确认原子级标签时还应检查力分量排列。列出 XML 标识、系数、稀疏文件、训练清单、运行参数及软件版本。核对训练数据中的个例不能替代独立测试。缺原始带标记结构或模型身份时保留版本疑点，不能把归档预测当作新运行结果。
