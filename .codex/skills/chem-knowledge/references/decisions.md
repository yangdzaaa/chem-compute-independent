# 用一条问题找到可以核对的证据

本篇使用快照 73。Mac 在解压目录内运行示例，无需配置计算引擎。项目主程序可把 `python3 -B search.py` 换成 `chem-compute knowledge` 并按主程序帮助选择输出格式。手册和 `guide.py` 收录本版选题、参数候选及原件字段，`search.py` 覆盖独立索引。@数字 是从零开始的段号，@T数字 是从 1 开始的表序号，@meta 表示记录字段。复算账目保留来源编号和输入能量，未附原始坐标。

## LIB01 · 要找一项参数、一个反应或一次错误，先搜哪里？

检索词：使用教程 入门 搜索 怎么查 Mac 离线 使用说明 数据库 路径 专家版 案例

先确定交付物。要知道如何判断，先查问题手册。要知道某版软件或某个体系的实际记录，回到独立索引。要知道自己的计算是否成功，仍需自己的输入和输出。比如 ENCUT 的定义见 `method:VASP.ENCUT@0`，验证位点差值要查 VB01，输出里的收敛矛盾查 VR01，两者不能互相替代。

```sh
python3 -B guide.py 'VASP 位点能量 截断'
python3 -B guide.py --read VB01
python3 -B guide.py --source 'method:VASP.ENCUT@0'
python3 -B search.py --mode lexical --kind method ENCUT --json
```

按问题选证据类型。参数定义查 method 或 manual。反应热查 reaction 并连接 structure。异常日志先看 case、diagnostic，再核对 correction 的实际修改。定量结论找 paper 的原表和 attachment，review 只作导航。问题和测试定义有助于自测，不能当作独立实验。首次使用先运行 `python3 -B install.py` 校验包，再查 `python3 -B search.py --action status --json`。

## LIB02 · 库里有多少原件，为什么记录数、路径数和占用空间不一样？

检索词：知识库大小 去重 硬链接 备份 原件 重复 文件数 文件哈希 内容清洗 真正提炼

本版对可用记录按文件路径逐一核对 SHA-256。43,544 条记录指向 21,422 个路径，共 21,407 个不同的文件内容摘要。按摘要只计一次，文件字节合计 8,875,509,367，约 8.27 GiB。这只统计被可用记录引用的源文件，含归档、二进制、人工整理材料和生成文件。索引本身、其他目录和文件系统分配另计。不能将其当成纯文本字数、独立论文篇数或全部是科学原件。

例一，`dataset:oc22.md@0` 记录来源网址，`manual:P15@0` 提供数据集概述。两者指向不同路径、相同文件摘要，本机还指向同一物理文件。删除一个硬链接不能腾出这份文件的空间，却会破坏该入口的来源追踪。

例二，`case:nrr-a281d952534eb8581759@meta` 与 `diagnostic:nrr-8616edf37904d431a893@meta` 位于同一 JSON 文件的不同字节区间。删重时先比文件，再比成员名或区间及对应内容散列，最后比较它们在研究中的含义。相同文件的不同片段可能分别代表成功和失败。

## LIB03 · 为什么只查 active 记录会把暂缓项带进答案？

检索词：held available current 质量告警 可见性 暂缓 状态 快照 指纹 审阅等级 L4

先查快照和状态，再看逐项可见性。快照 73 的 current 有 43,544 条可用、120 条暂缓，其中 2 条底层记录的原始状态仍是 available。整理后的决定会改变可见性。按底层 active 或文件是否在磁盘上筛选会多纳入材料。

用一条可用项理解另一层区别。`diagnostic:nrr-8616edf37904d431a893@0` 可查，但来源标记未收敛。它适合排查标签筛选和诊断，不应参与收敛能量排名。相邻数据 `case:nrr-a281d952534eb8581759@0` 即使来源标记已收敛，也只说明该标记存在，不能据此保证参照态统一。两条原始单位栏都是 H，先从该数据说明确认定义再换算。

审阅时分别记录可见性、原件核验、计算收敛和拟使用的物理量。按需用 `--state held` 排查暂缓原因，另列待查清单。缺证据只影响依赖它的结论。

## LIB04 · 来源号、记录号、指纹、压缩成员号各能证明什么？

检索词：source_id fingerprint sha256 member_sha256 part locator DOI 记录号 引用格式

以 `method:VASP.ENCUT@0` 为例。source_id 为 VASP，表示来源集合。同集合还有 EDIFF、ISMEAR 等条目。id 为 method:VASP.ENCUT，revision 为 0，记录指纹以 3c9e835b 开头，文件散列以 8f0957dd 开头。用完整指纹确认所引用的记录版本，用文件散列确认文件字节。前缀只用于人工辨认。

以 `case:vasp-c137f6d11246fed4f429@meta` 为例，整包是 vasp.zip，里面有多个名叫 OUTCAR 的成员。使用完整 member 路径和 member_sha256，再按解压后的文本行号查 VR01。只写 OUTCAR 或只给整包散列都不够。

建议记录快照、完整记录号、版本指纹、段号或表行、原始文件与成员散列、实际引用的量和条件。换库后，若旧指纹不再匹配，先对照两个版本，不能让同名的新记录自动继承旧结论。

## LIB05 · 中文问题搜不到 AIMNet2 的 THF 设置，怎么缩小范围？

检索词：四氢呋喃 AIMNet2 THF CPCM 空结果 关键词 同义词 lexical terminology 语义检索

快照 73 用词法模式搜索“AIMNet2 四氢呋喃”没有命中。换成文档拼写 `AIMNet2 THF` 后，在 `manual:aimnet_models@0` 可定位 AIMNet2-Pd 模型带 THF 的 CPCM 隐式处理。不能把这一条推广为所有权重自带相同溶剂。继续核对模型族名、实际加载的版本、元素与电荷范围，见 ML03。

```sh
python3 -B search.py --mode lexical --kind manual 'AIMNet2 THF' --json
python3 -B search.py --mode lexical --action get manual:aimnet_models --part 0 --json
```

词法模式适合精确标识，但大小写可能折叠。比如 `reaction:UmVhY3Rpb246NDM1NTM3@0` 的表面是 Co₁₆(100)，气相吸附物为 CO，两串字符只有大小写不同。查原始组成、物种和反应位置，保留同位素与溶剂变体。具备术语或语义扩展时查看匹配词和命中部位。扩展得到的近义词不应作为原文逐字引句。

## LIB06 · 工作流返回了示例，怎样确认它回答的是这次问题？

检索词：workflow hits task_search gaps examples_only FeNi 六个羟基 没命中 反应式

用电催化工作流查“FeNi(012) 六个羟基”，本快照的词法检索返回空 hits 与 no_task_matches_on_page。workflow.example 仍指向 Cu 上的 NO 单吸附 `reaction:UmVhY3Rpb246NDU2NjYy@0`，它只是该工作流的默认练习。先从问题或材料清单确认精确组成，不能仅凭相似名称补出化学式。

在确认为 FeNi₁₇H₁₈O₃₆(012) 的前提下，按下式查回 `reaction:UmVhY3Rpb246NDM3OTA4@0`。负系数属于源数据的计量约定，转到等号另一侧后变正。

```sh
python3 -B search.py --mode lexical --action workflow chem-electrocatalysis --kind reaction --other 'FeNi17H18O36 (012) 6H2O(g) - 3H2(g) + * -> 6HO*' --json
```

先检查 hits 中的 id 和 task_search.reaction_selection，再核结构与能量。一次输入两个晶面或混入比较问句时应拆成独立反应，分别保存检索式。候选为空时，写下究竟缺晶面、组成、物种、来源还是正文。

## LIB07 · 从一条 NO 吸附能，怎样追到三份确切的结构？

检索词：Cu(111) NO 气相 吸附态 裸板 related ASE ID Eads 结构号

按 `reaction:UmVhY3Rpb246NDU2NjYy@0` 的 structure_ids 对齐物种。不要把 related 结果的前 3 项自动当作反应式顺序，关联结果还可能含数据集和审阅记录。

| 角色 | 来源 | 总能 eV |
|---|---|---:|
| NOstar | `structure:5b779e9d457afea5b2e9e08cbb8fd702@meta` | −58858.42291888 |
| star | `structure:4df8d0ad7121107aca098ce8b6a157fe@meta` | −58120.14436900 |
| NOgas | `structure:f25f65620d7abf4cdc44c6e3c6660248@meta` | −737.28164447 |

NOstar − star − NOgas = −0.99690542 eV，按未取整数据计算。负号对应这个参考反应放能。表内各项先行取整后再算，最后几位可能不同。见 EC01 的适用范围和 MOD15 的构型判断。

```sh
python3 -B search.py --mode lexical --action related reaction:UmVhY3Rpb246NDU2NjYy --json
python3 -B guide.py --reaction reaction:UmVhY3Rpb246NDU2NjYy
```

若只需数值复核，读取计量、能量和来源散列即可重建加和。若需判断 NO 哪端朝下，还要读结构坐标，按晶胞和周期方向判断最近邻。两项任务需要的证据不同。

## LIB08 · 同一个反应只返回一条，如何避免漏掉第二种参照？

检索词：Cu NO2 解离 分页 next_offset compare different_reference_basis 两个能量

```sh
python3 -B search.py --mode lexical --kind reaction 'Cu(111) NO2* + * -> NO* + O*' --limit 1 --json
python3 -B search.py --mode lexical --kind reaction 'Cu(111) NO2* + * -> NO* + O*' --limit 1 --offset 1 --json
python3 -B search.py --mode lexical --action compare reaction:UmVhY3Rpb246NDU2NjUx --other reaction:UmVhY3Rpb246NDU2NjUz --json
```

第一页只有 1 条，matching_records 为 2，next_offset 为 1。两个候选属于同一研究、同种引擎和泛函。路径端点 `reaction:UmVhY3Rpb246NDU2NjUx@0` 得 +0.34610814 eV，独立结构 `reaction:UmVhY3Rpb246NDU2NjUz@0` 得 +0.02542965 eV。

比较时返回 different_reference_basis，right_minus_left 为空。前者末态为同一胞内的产物，后者用独立板和洁净板组合。不能把空值补零，也不能把差额直接叫作模型误差。要算逆向势垒只能用同一路径的末态和峰值，见 KIN05。

## LIB09 · 为什么同名的 Pt、Ru、Ni 上 NO₂ 解离连正负号都对不上？

检索词：同名反应 参照选择 符号翻转 Pt Ru Ni NO₂ 解离 共吸附 独立板

对快照 73 全部 1,704 条可用反应按**原始显示标题**分组，得到 1,372 个标题，其中 12 个标题兼有不同的能量定义。下列三组尤其不能按标题合并。两数均为电子能差，单位 eV。

| 体系 | 路径末减首 | 独立结构带号和 |
|---|---|---|
| Pt₂₇(111) | +0.117695 `reaction:UmVhY3Rpb246NDU2NjUy@0` | −0.346384 `reaction:UmVhY3Rpb246NDU2NzQy@0` |
| Ru₃₆(0001) | +0.569247 `reaction:UmVhY3Rpb246NDU2NzIx@0` | −1.766426 `reaction:UmVhY3Rpb246NDU2Njgx@0` |
| Ni₂₇(111) | +0.364017 `reaction:UmVhY3Rpb246NDU2NzM3@0` | −1.864940 `reaction:UmVhY3Rpb246NDU2NzA2@0` |

Pt 的 neb0 与独立 NO₂* 共享 `structure:a2e4b34e12838827546462a7e90aa24b@meta`。即使初态相同也应逐一核对产物构型、表面数量、覆盖度和邻位约束。若要分离侧向相互作用，需相同晶胞和计算设置下的单物种及共吸附对照，并处理结构重排。不能把这两数之差全归为相互作用，更不能取均值代表真实反应能。

## LIB10 · 一千多条反应怎样复算，什么情况下不能把系数直接乘总能？

检索词：全量复算 计量规则 账目 负系数 整胞 多吸附物 可重复性 raw_match cell_match

构建时读取 23 份原始反应 JSON 和 2,932 份对应的扩展 XYZ，逐个核对文件散列、结构 ID、原子序列、计量和能量。三类的算法不同。

- **1,610 条带符号计量**。按“产物系数减反应物系数”形成 ν，求 ΣνE。以 `reaction:UmVhY3Rpb246NDczMjQ0@0` 为例，H₂O(g) − H₂(g) + * → O* 的 H₂ 最终系数是 +1，得到 +1.737539 eV。
- **89 条路径端点**。按 neb 后的整数排帧，检查编号连续、元素顺序相同。末减首得到反应能，最大帧减首帧另存。即使另附气相结构也不重复加入，见 `reaction:UmVhY3Rpb246NDU2NjQ5@0`。
- **5 条多吸附物整胞**。只对已由原子清单核实的这几条，产物胞计一次。以 `reaction:UmVhY3Rpb246NDM3OTA4@0` 为例，原产物系数 6 表示六个 OH 已在这一块板内。有效加和为 E(六 OH 板)−E(板)+3E(H₂)−6E(H₂O)，结果 +11.68819143 eV。若乘六次整板，金属原子不守恒。不得把例外自动套给其他记录。

绝对核对容差 10⁻⁵ eV 无相对项，全体反应能的最大绝对残差约 1.54×10⁻¹¹ eV。这只检验能量引用和算术。结构优化、势垒、自由能与反应活性需各自验收。Mac 可用 `guide.py --reaction 完整记录号` 查原计量和实际加和项。

## LIB11 · 平均每 H 与再加一个 H，哪一个能支持覆盖度选择？

检索词：增量吸附能 覆盖度 FeNi Hstar 差分 次序 平均电子能 氢气参照

FeNi₂₃H₂₀O₄₈(001) 的三条记录都用 VASP_5.4.4、PBE+U，并共享裸板和 H₂ 的结构 ID。先定义 A(n)=E(板+nH)−E(板)−nE(H₂)/2。以下是这一组**已给构型**的数据。

| n | A(n)，eV/胞 | A(n)/n，eV/H | 记录 |
|---|---:|---:|---|
| 3 | −6.70575120 | −2.235250 | `reaction:UmVhY3Rpb246NDM3OTE4@0` |
| 4 | −8.53083146 | −2.132708 | `reaction:UmVhY3Rpb246NDM3OTE3@0` |
| 8 | −15.22317034 | −1.902896 | `reaction:UmVhY3Rpb246NDM3OTE2@0` |

3→4 的单步差是 −1.82508026 eV。4→8 的**区间平均**为 (−15.22317034+8.53083146)/4 ≈ −1.673085 eV/H，不能说第八个 H 就是这个数。若几何发生重排，差值还含底物弛豫与既有吸附物重排。

选稳定覆盖度时还要补齐候选位点和相同覆盖度下的排布，统一氢化学势及自由能修正后比较各态的热力学势。只有 3、4、8 三点无法排除中间覆盖度，也不能据此判断哪个步骤控制速率。

## LIB12 · activation_eV 为空而最高图像是零，是否可以填零势垒？

检索词：NEB 空值 null activation_eV image_max_eV 最高帧 端点 无势垒 缺失值

89 条路径中有 83 条带来源报告的 activation_eV，余下 6 条没有。对缺值组，3 条离散最高点相对首帧为零，另外 3 条为正。两种情况都保留空字段。

- `reaction:UmVhY3Rpb246NDU2NjQ5@0` 的 5 帧中首帧最高，末帧低约 1.793502 eV。离散帧尚未采到高于起点的构型，不能排除帧间极大值。
- `reaction:UmVhY3Rpb246NDMxNjM2@0` 的 16 帧中最高在末帧，末减首与最高减首都是 +0.141385 eV。形式反应写 OH* → OH*，需看实际几何和环境才能判断过程。
- `reaction:UmVhY3Rpb246NDMyMzM1@0` 的 7 帧中也是末帧最高，差 +1.226086 eV。正数本身不证明有内部鞍点。

要求两端稳定性、相邻图像的结构连续性、路径力和最高点精修证据。制作训练标签时分别存作者报告、离散最大值和自己验证的势垒，保存空值类型和原因，不能用任意一个代填另一个。

## LIB13 · 只拿到审阅编号 R08 或 R71，怎样回到能引用的那一句？

检索词：审阅笔记 来源追踪 trace location_id binding 审核 R08 R71 原文 转引

```sh
python3 -B search.py --mode lexical --action trace review:R08 --json
python3 -B search.py --mode lexical --action trace review:R71 --limit 2 --json
python3 -B search.py --mode lexical --action trace review:R71 --limit 2 --offset 2 --json
```

`review:R08@0` 是审阅者的归纳。trace 只返回一个绑定位置，即 `method:VASP.EDIFFG@0`。查明正值按相邻离子步能差停止、负值按力、零值按步数，并核查 MD 例外。若要判断实际文件，还需 VR03 所示的末步证据。不能把审阅笔记当成这次计算的输出。

`review:R71@0` 的追踪包含 2 个段落、30 行主表和 30 行支持表，共 62 个位置。只取前两项会漏掉原表与更正表。沿 next_offset 读取，存下相关 location_id、binding 和 query_args。核对 `paper:PMC6018516@T11` 与 `reference:PMC6063197@T1` 的同一方法列。same_version 只说明绑定的版本吻合。若只有 link_only，回到来源补版本定位。取回证据本身不会将 answer_verified 变成已核准。

## LIB14 · 打印的表 11、程序的第 1 张表、原式（3）为什么编号不同？

检索词：tables formulas 表格 表序号 印刷表号 printed_label 化学式 上下标 XML 更正 DOI

原文 `paper:PMC6018516@T11` 和更正 `reference:PMC6063197@T1` 都印为 Table 11。下列命令各返回对应文件的第 30 行 Average。按表头定位最右端的 MN15，原值 9，更正为 11。复算全部 28 类见 REV01。

```sh
python3 -B search.py --mode lexical --action tables paper:PMC6018516 --part 11 --other Average --json
python3 -B search.py --mode lexical --action tables reference:PMC6063197 --part 1 --other Average --json
python3 -B guide.py --source 'reference:PMC6063197@T1'
python3 -B search.py --mode lexical --action formulas reference:PMC9033082 --json
```

get 的 part 从 0 起，tables 的 part=0 先列目录，正整数按表序号取行。查公式先列出全文的 formulas，再读 printed_label 与 anchor。更正中两式的 index 分别是 1、2，印刷式号是 3、4，位置见 `reference:PMC9033082@3`、`reference:PMC9033082@4`。公式查询的 part 可用于表格范围，不能拿公式顺序号当作表序号。若扁平式把上下标挤在一起，优先查结构化 expression 和原件，不能猜电荷。REV05 给出守恒核对。

## LIB15 · 只有摘要、测试文件名或已抽取的数据行，各能回答到哪一步？

检索词：摘要 原件不在包里 not_bundled 测试案例 缺证据 反应动力学 maximum rates

```sh
python3 -B search.py --mode lexical --action workflow chem-knowledge --kind reference --other 'maximum rates constituent steps' --json
python3 -B search.py --mode lexical --action get reference:R15 --part 0 --json
```

`reference:R15@0` 的 role 为仅摘要，只有一段。它支持在单位化学计量数和其余步骤准平衡等假设下讨论最大速率方法。若要对一个带分支、非单位计量的网络逐式验证，需要全文和网络定义。不能从摘要缺少例外条件推断例外不存在。

`case:vasp-c137f6d11246fed4f429@0` 的索引正文只标明计算输出样例。包里可核成员定位、指纹和 VR01 的选定复算结果。要重新逐行读取原始 OUTCAR，仍要完整库中对应 ZIP。相比之下，`paper:PMC12169611@T4` 的行列在独立包内，足以复算表头定义的百分差，但无法恢复未舍入的仪器或模拟原始量。

把证据写清楚，例如“按快照 73 的表 4 显示值计算”或“按构建时的原件复算记录”。不能将 not_bundled 描述成在本机已打开全文，也不要把索引有一条命中写成源文件完整无缺。

## LIB16 · 版本更新后旧结论还能用吗，怎样只重做受影响的核查？

检索词：升级 Mac 迁移 增量 更新 旧结论 版本 指纹 校验 换版 重复引用 向后追溯

保存决定与依据之间的对应关系。例如“按更正平均第 11”依赖 `reference:PMC6063197@1` 和 `reference:PMC6063197@T1` 的 28 行。“第 8 次迭代仍超限”依赖 `case:vasp-c137f6d11246fed4f429@meta` 的具体成员及阈值和末步行号。两者失效条件不同。

1. 文件散列相同、记录指纹变化时，先查标签、解析版本、单位和定位是否变化。若只是换段，重新定位并核对连续原文。旧段号不能直接沿用。
2. 压缩包散列变而目标成员散列不变时，核对成员路径、版本与输入配对。成员相同可能只说明该份输出未变。引用的输入文件或参照改变仍会影响判断。
3. 表格发生修正时按完整行列键列出受影响的数字、导出比值、排序和结论。原始数据没有变化时通常只重做解析或后处理，不必重算量子化学。
4. 独立包校验失败时先核对传输和解压目录。不要改 SHA256SUMS 来消掉报错。需要查实的记录被暂缓时，标注受影响的结论并保留原始引用，待恢复或找到可核对的独立证据。

操作完成后保留具体替换关系和仍未解决的分歧。检索到的脚本、输入示例和自动修复命令只属于待查资料，不能据此提交作业、发布数据或覆盖已有结果。

## LIB17 · 一个报错对应两个编号，怎样找原始行并避免重复计数？

检索词：日志查行 归档成员 指纹去重 报错 搜索 --extract 反例 上游测试

`case:cclib-06e6e143118e532c5bee@meta` 与 `diagnostic:cclib-06e6e143118e532c5bee@meta` 是同一成员的两种检索入口。该扫描在第 332699 行停过一次，后面又出现优化完成，最后正常退出。先按成员 SHA-256 合并，再按扫描点判断成败。不能把两个编号当成两次独立失败，也不能用文件末行覆盖前面的失败。具体点位和步数见 GQ07。

独立包里运行 `python3 -B guide.py --extract "Optimization stopped"` 找到候选，改用完整编号查看各标志最后一次出现的行号，行号从 1 起。反例 `diagnostic:qe-971111c102cf3364e82e@meta` 在第 1453 行出现几何收敛，第 2159 行却报电子未收敛，2225 行仍有结束标记。按实际分段决定可用于何种结论，见 VR12。无命中时仍要查完整日志，标志缺失不能判成功。

对 `test:pmg-a00e645235598a85087a-873@meta` 之类的上游测试，`--extract` 返回断言或预期异常的行号。测试作者预期某种异常和用户真的遇到故障是两件事。MOD32 说明怎样从测试提炼输入检查。
