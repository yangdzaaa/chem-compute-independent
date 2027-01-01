# 从可用标签到能交付的模型

ML01–ML04 查标签、身份和适用域，ML05–ML10 处理拆分、搜索和解释，ML11–ML18 聚焦原子势、主动学习及验证。每题中的 @ 是快照 73 的零起始段号，@meta 指整条记录的元数据。下述自拟算例只用于检查量纲与算法。GAP-17 数值是对已保存预测的复算，未重新拟合或执行势模型。

## ML01 · 数据里已有能量，哪些行能进入氮还原训练集？

检索词：NRR ACS_NRR final_energy current_energy Ecomp_energy converged H 偏压 标签筛选

先写目标列的物理定义。训练弛豫终态能量时，输入必须指向对应终态，收敛和能量均要有证据。若任务改为中间结构上的可微势，则另查每一步电子收敛、能量和力能否与同一几何一一配对。两类样本不能靠“取最后一个非空能量”合并。

对[原数据](https://github.com/cote3804/NRR_data)的 `ACS_NRR.json`，按记录 locator 的字节偏移与长度读取，再核对 member_sha256。两条记录揭示了不同错误。

- Ag_111/N/−0.50V/02 在偏移 10938790、长度 8657 的对象中，`converged=false`，`final_energy` 是字符串 `"None"`，并非 JSON 的 `null`，`current_energy=3780.677635917299`。读取时显式识别这个缺值标记，不能只检查字段存在或字符串非空。它能作为优化失败样本，不能作为终态能量标签。见 `diagnostic:nrr-8616edf37904d431a893@0`、`diagnostic:nrr-8616edf37904d431a893@meta`。
- Ir_211/NH2/−0.25V/03 在偏移 62983600、长度 23378 的对象中，来源标记已收敛。`final_energy` 与 `current_energy` 同为 −2675.3931693701907，`Ecomp_energy` 为 −2764.3029587117203。两字段相差约 88.90978934，原始单位记作 H。即使数值来自同一对象，也不能把分解字段替代终态能量或把差值解释为吸附能。见 `case:nrr-000941a4bd231f851ac9@0`、`case:nrr-000941a4bd231f851ac9@meta`。

独立包可用 `guide.py --extract` 查来源字段与定位，见 ML25。复核其他字段仍需完整源文件。明确 H 的含义、势标、电子库参照、化学计量和洁净面来源后再统一标签。按金属、晶面、偏压分列筛前和筛后样本量。若某类只留下易收敛结构，模型对困难构型的表现仍未知。

## ML02 · 同名 OC20 数据为什么一份是吸附能，另一份是总能？

检索词：OC20 OC22 UMA S2EF IS2RE adsorption energy total energy sid 引用能量 氧化物 电催化

先查发布批次、任务头、标签变换和输入结构阶段。原始 OC20 的结构到能量和力任务，与从初始构型预测弛豫终态能量的任务，共用体系身份也不代表几何与目标相同。原始 OC22 的 S2EF-Total 用 DFT 总能。其转换文件按 system ID 提供要加到原始 OC20 吸附能上的参照项。见 [OC20 的数据任务](https://github.com/facebookresearch/fairchem/blob/main/docs/catalysts/datasets/oc20.md)、`manual:P14@0`、`manual:P15@0`、`manual:P15@2`。

**先做一行可逆核对**　若该版定义 `E_ads=E_total−E_ref(sid)`，那么 −1.20 eV 的吸附能加 −501.30 eV 的对应参照，恢复为 −502.50 eV。再减去同一参照必须回到原值。不同表面和吸附物的参照各异，不能用全库平均偏移。不要对不可信来源的序列化文件直接执行反序列化。

[UMA 版说明](https://github.com/facebookresearch/fairchem/blob/main/docs/core/uma.md)特别写明 OC20 已重新计算为总能。若任务已经输出这个版本的总能，再加旧参照就会重复移位。见 `manual:P18-2651a8dba0041ffb6976@14`。即使统一了目标列，也需核对泛函、赝势、U、自旋和偶极修正。不同理论水平宜分层验证或分别建模。

## ML03 · 元素都受支持，能否用这个预训练模型做当前反应？

检索词：AIMNet2-Pd THF CPCM charge multiplicity 多重度 溶剂 适用域 金属表面 模型头

把任务写成“元素、总电荷、多重度、周期性、溶剂、电子参考、训练构型类型、目标量”的组合。元素表只排除了编码层面的不支持。先用两个目标域的对照构型，检查相对能和受力方向，再决定是否仅用于预优化、排序或定量预测。

例如 [AIMNet2-Pd](https://isayevlab.github.io/aimnetcentral/models/aimnet2pd/) 以 B97-3c/CPCM 的 THF 参考训练。若问题是 THF 中分子 Pd 配合物的相对构型，可对照同一参照的量化结果。若问题是气相结合能、另一种溶剂中的自由能或周期 Pd(111) 的吸附，原模型的溶剂贡献和训练环境会影响可比性。不能再无条件叠加一次 THF 连续介质校正。见 `manual:aimnet_models@0`。

对反应路径，核对反应物、中间体和产物是否处于同一适用电子态。某个模型支持指定多重度，并不证明它同时覆盖 Pd、该溶剂和多参考断键情形。若只验证了平衡极小值，另取拉伸键与改变配位的结构测试。跨自旋面时保留分态参考，不能仅凭单头势给出自旋交叉。见 `manual:aimnet_models@1`。

## ML04 · 训练和测试有近邻帧，怎么量化泄漏的实际影响？

检索词：GAP-17 Cambridge DAS leakage 随机帧划分 随机划分 母轨迹 训练测试重复 数据泄漏 重复构型 跨集重叠 split_test.xyz 晶胞 轨迹

第一轮按元素顺序、周期边界、晶胞和坐标做精确匹配。第二轮再查周期平移、对称置换、结构弛豫前后及相邻时间帧。距离直方图可筛候选，但多个不同结构可有相同距离集合，几何等价需再做原子映射。即使几何完全不同，只要共享母轨迹，面向新轨迹的评估仍应以母轨迹分组。

[碳势数据](https://doi.org/10.17863/CAM.7453)中测试帧 385 与训练帧 3519 重复，386 和 387 均与训练帧 3527 重复，帧号从 1 开始。原件见 `dataset:cam7453@meta`，在 `E_F_tests/train_das/split_train_initial.xyz` 与 `E_F_tests/test_das/split_test.xyz` 之间按上述第一轮规则核实，诊断见 `diagnostic:gap17-overlap@0`。对 `E_F_tests/test_das` 内同一份存档预测按这三个编号排除，复算结果如下。

| 条件 | 帧数 | 力分量数 | 每胞能量 RMSE (eV) | 力分量 RMSE (eV/Å) |
|---|---:|---:|---:|---:|
| 原测试集 | 450 | 85,011 | 3.124609 | 1.082247 |
| 排除三帧 | 447 | 84,435 | 3.121744 | 1.082607 |

原表见 `case:gap17-test@1`、`case:gap17-test@4`，剔除结果见 `case:gap17-filtered@1`、`case:gap17-filtered@4`、`case:gap17-filtered@6`。两项误差变化方向相反。这里观察的是改变评估样本后的敏感性。若要估计泄漏对模型选择的影响，需要重建分组、在清洁训练与验证集上重新选模，并保留新的外部评估集。

## ML05 · 新骨架、新金属、新吸附物，应该怎样留出？

检索词：GroupKFold scaffold Lo-Hi OOD 泛化 组划分 ood_cat ood_ads ood_both 宏平均

[留一金属与同金属留晶面示例](workflows.md#评估模型对未见金属的预测效果新金属留一元素交叉验证限单金属非合金)：先从结构来源核实元素或晶面族，不能用合金配方或新晶面代替未见元素。

让留出单位匹配将来的提问。新分子骨架按骨架分组，同一母表面上的衍生吸附构型按母结构分组。只留出“吸附物＋催化剂”的组合，可能让两个成分都在训练中出现。若问题要求两者均未见过，分别列出两端的训练集合，对每个测试样本同时检查两个集合的排除条件。OC20 对吸附物、催化剂组成、两者同时外推分别命名。见 `manual:P14@1`。

先合并必须一起分配的同源关系，再做分组交叉验证。[GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html) 要求不同组数至少等于折数，不能把一个长轨迹人为切开凑五折。见 `manual:L01-db630f0b1045d1daeb73@0`。若同源关系把数据连成一个大组，应改用真正独立的数据或收窄泛化主张。

**两种平均会改变决策**　若 A 组 90 个样本的 MAE=0.1 eV，B 组 10 个样本的 MAE=0.9 eV，则逐样本平均 0.18 eV，两组等权平均 0.50 eV。新体系等概率出现时后者更贴近用途。论文中经典 ML 在骨架拆分下分布内与分布外 ROC-AUC 的 Pearson r=0.94，在 Lo-Hi 拆分下降到 0.19。它衡量跨模型的性能关联，不能当作某个模型的 AUC。见 [分布外评测](https://doi.org/10.1021/acs.jcim.5c00475)及 `paper:PMC12529777@85`、`paper:PMC12529777@86`。

## ML06 · 特征已经全表标准化过，还能用交叉验证补救吗？

检索词：Pipeline StandardScaler feature selection 数据预处理 嵌套交叉验证 标签置乱 训练折 泄漏

先恢复到未用过全体统计量的输入。外层划分代表新样本，内层在外层训练组中选择特征、超参和早停轮次。插补、缩放、相关筛选、降维、监督选列以及从数据拟合的基线偏移都只能看到当前拟合折。每个外层验证组只接收已经冻结的变换。固定常数的单位换算可独立完成。见 [嵌套选择](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)与 `manual:L01-11a0905b008cd4198ac4@0`。

自检时拿训练列 [1,3] 和留出值 11。训练均值 2、总体标准差 1，留出值应变成 9。若留出再大也只变成约 1.4，要查是否全表拟合。保留每折拟合行 ID 和变换参数。见 `manual:L01-0003e7a8b38bcb7b71b3@0`。

可在合法的独立组层级随机置换标签，重新执行完整建模过程作为负对照。若反复置乱后仍系统性优于只用训练组标签分布的朴素基线，先查重复身份、跨折拟合和置乱程序。真实标签优于置乱结果只说明存在可利用的关联，不能排除后验特征泄漏。[scikit-learn 的示例](https://scikit-learn.org/stable/common_pitfalls.html)在无信息特征上先全表选列得到 0.76 的准确率，改成仅在训练集选列后得到 0.50。不能把这 0.26 套用成自己的误差修正值。见 `manual:leaks@1`、`manual:leaks@2`。

## ML07 · 小样本回归先调 Ridge 的 α，还是 SVR 的 C、γ、ε？

检索词：Ridge alpha SVR RBF gamma epsilon 正则 误差容限 核宽度 学习曲线

保持同一组划分，先比较训练中位数基线、线性 Ridge 和非线性候选。Ridge 的平方误差和加 α‖w‖²，未缩放时同一物理特征换成大数值单位会缩小所需系数，从而减弱相对惩罚。折内缩放后用对数间隔搜索 α。若复杂模型只在样本随机拆分下领先，优先重查同源泄漏。见 `manual:L01-188b150d13be98774c5c@0`、`manual:L01-0003e7a8b38bcb7b71b3@0`。

RBF 核为 `exp(−γ‖x−x′‖²)`。在当前训练折的缩放坐标中，若代表性距离为 3，选 γ=1/9 时该距离的核值约 0.368。可围绕这一尺度测试更局部与更平滑的模型。若所有非对角核值都近 0，先查尺度和 γ，再考虑加大 C。若几乎都近 1，查是否输入丢失了区分结构的信息。见 `manual:L01-5c35c06ca5a051e0c17a@8`。

[ε-SVR](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html) 的 ε 与训练目标同量纲。若可容差为 0.05 eV，目标按训练折标准差 0.25 eV 缩放，则相应 ε 为 0.2。较大 C 对超出容差的偏差施加更高代价。比较时把误差还原到 eV 并查看最差来源组。在项目接口只开放部分搜索轴时，固定的 γ 和 ε 也要列出。见 `manual:L01-a88c2ab1a96e93f51765@0`。

## ML08 · 只够测少数组合，怎样读懂期望改进和边界最优？

检索词：Bayesian optimization EI LogEI acquisition 搜索预算 超参 边界最优 不确定度

锁定训练组、内层折、指标和资源上限。最小化实测交叉验证损失时，若当前最佳为 b，下一点损失 Y 的期望改进是 `E[max(0,b−Y)]`。用正态近似 Y∼N(μ,σ²)，对 Y<b 的区域积分得 `(b−μ)Φ(z)+σφ(z)`，z=(b−μ)/σ。σ=0 时取确定性改进。若按 [BoTorch 示例](https://botorch.org/docs/v0.15.0/tutorials/compare_mc_analytic_acquisition/)使用最大化接口，可用负损失并同步改变最佳值的符号。见 `manual:L08-06f772db160ce9691301@0`。

算例中 b=0.20 eV，候选 A 的 μ=0.19、σ=0，EI=0.01 eV。B 的 μ=0.20、σ=0.05，EI≈0.01995 eV。B 值得下一次测量，但在实际测量前不能替代当前最佳。这里的 σ 描述参数空间中的代理模型，不能当作某个分子的预测区间。

若最佳点位于搜索边缘，先查相邻点的实测差异、折间排序和约束，再决定是否在剩余开发预算中扩展范围。测试成绩揭晓后再扩展相当于新增一轮开发，应另留独立评估。报告候选数、实测数、实测最佳值与未覆盖方向。

## ML09 · 筛选阳性很少的材料，0.5 阈值和高准确率够用吗？

检索词：classification calibration 分类阈值 precision recall 混淆矩阵 筛选预算 失误成本 可靠性

先把命中定义绑定到可观测阈值，分开观测缺失与真实阴性。1,000 个候选中 20 个阳性，全判阴性也有 98% 准确率，但召回率为零。若只能复核 30 个，某模型前 30 个中 12 个命中，则 precision@30=40%，召回率 60%，命中率为总体 2% 的 20 倍。只有前 30 个做过验证时，不能由它们倒推出全集召回率。

若概率已在代表部署分布的独立验证组上校准，且只计误报成本 C_FP 和漏报成本 C_FN，则判阳的期望损失为 (1−p)C_FP，判阴为 pC_FN。两者相等给出阈值 C_FP/(C_FP+C_FN)。若漏报代价是误报的九倍，阈值为 0.1。固定可核查数量时还要受预算约束。模型排序分数未经校准时避免直接套这个概率阈值。

在开发组内按来源交叉拟合校准器和选择阈值，再在独立组看实际阳性率、分箱样本量和错误成本。换采样先验或材料家族后重查校准。参见 [分类决策](https://scikit-learn.org/stable/modules/classification_threshold.html)、[概率校准](https://scikit-learn.org/stable/modules/calibration.html)、`manual:L01-27000b953e9d46bf9ef5@0`、`manual:L01-17d0338dcada4ec8d961@0`。

## ML10 · SHAP、置换重要性和短公式给出不同结论，哪个能解释机理？

检索词：SHAP TreeExplainer permutation importance 共线性 SISSO symbolic regression 量纲 解释性

先对齐问题。SHAP 分解某一模型输出，置换重要性衡量打乱特征后指定评分怎样变化，稀疏公式寻找给定候选空间中的近似关系。三者都受训练分布和描述符选择影响。

- 固定 SHAP 背景样本、相关性处理方式和输出空间。若基线 0.4、两项贡献 −0.3 与 0.5，重构输出 0.6。若该输出为 log-odds，才经 logistic 转为概率约 0.646，不能直接把每项当作百分点。[TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) 见 `manual:L02-1087619a03a48025e719@0`、`manual:L02-1087619a03a48025e719@4`。
- 比表面积与粒径高度相关时，单独打乱其中一列仍可能由另一列恢复信息。先用训练组识别相关簇，再在独立评估组整簇同序置换，比较单列和整簇的评分损失。对和为 1 的组分向量还需避免生成不可能的输入。见 [多重共线示例](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html)、`manual:L01-3ecd28a84751028747a4@0`。
- [SISSO](https://github.com/rouyang2017/SISSO) 高维搜索输出的低维中间解，并不保证等于单独优化该维数的最优模型。按实际复杂度重做训练折搜索，对每一项检验单位和定义域。例如对数的自变量须无量纲，应写 ln(c/c°)，比值项要检查分母接近零的外推点。见 `manual:L03@8`。

若要上升到机制假设，提出能把相互竞争解释区分开的新结构或受控扰动，固定混杂因素后验证。仅有模型内部解释时，把结论限定为模型依赖。

## ML11 · 换参考方法后总能整体错位，先对齐零点还是继续训练？

检索词：MACE E0s estimated average isolated atom 能量偏移 组成矩阵 秩亏 缺陷形成能 解离

先用冻结的预训练模型在训练组中各取不同配比和同配比异构体，令 `rᵢ=Eᵢ,ref−Eᵢ,base`。若力基本一致、同配比能量差也准确，但绝对残差随元素数变化，可试 `r≈Nδ`。NᵢZ 是构型 i 中元素 Z 的原子数。用训练组最小二乘估计 δ 后锁定，再检查验证组的相对能、力和跨配比残差。常量偏移在固定组成内对坐标的导数为零，不能修复错误受力。

只有 H₂O 和 (H₂O)₂ 时，计数组成为 (2,1) 和 (4,2)，只能识别 `2δ_H+δ_O`。即使最小二乘给出两列数字，也缺少把它们迁移到 H₂O₂ 的证据。补独立配比，或在同一电子设置下取得可信的孤立原子参照并核实基态自旋。项目中只允许全局每原子平移的接口，不能声称做过逐元素拟合。

[MACE 微调指南](https://mace-docs.readthedocs.io/en/latest/guide/finetuning_guidance.html)区分用模型残差估计的 `estimated` 和直接拟合相互作用构型总能的 `average`。从头训练的选项不能照搬为迁移学习的默认值。有可学习原子偏置的头还需直接测试孤立原子与伸长键极限。见 `manual:P02@2`、`manual:P03@0`、`manual:P03@2`。

## ML12 · 能量误差很小，力方向或应力却相反，怎样排除标签错误？

检索词：force_consistent stress virial strain 有限差分 应力符号 Voigt 约束 受力方向

选一帧非平衡结构并锁定原子序、晶胞、单位与电子状态。对一个未冻结坐标 x，构造 x±h 的单点能量，计算 `Fₓ≈−[E(x+h)−E(x−h)]/(2h)`。算例 h=0.001 Å，正向能量比负向低 0.004 eV，故 Fₓ≈+2 eV/Å。把 h 减半和加倍检查平台。h 太大会受非线性影响，太小时能量噪声除以 h 被放大。先在同一个模型内部验证导数，再比较参考值，避免混淆代码一致性和拟合精度。

- 若所有力反号，查梯度与负梯度。若只有特定元素或冻结层异常，查原子置换和约束掩码。若只有带展宽的金属异常，检查是否用了与力一致的能量。[ASE 差分接口](https://docs.ase-lib.org/ase/calculators/fd.html)有不同入口，显式记录 `force_consistent`，见 `manual:M06-8aa70cfc64abd9d79fde@0`。
- 对静态构型、拉伸为正的应力约定，保持分数坐标固定，将 x 方向晶胞分别乘 1±h，用 `σₓₓ≈(E₊−E₋)/(2hV₀)`。应变 h 无量纲，E 用 eV、V₀ 用 Å³ 时得到 eV/Å³。压力约定、维里量和应力之间可能差负号及体积因子。先核验法向应变，再查剪切应变是否使用工程剪切量。
- ASE 的常用六分量顺序为 xx、yy、zz、yz、xz、xy。用有非零剪切的测试帧验证顺序，静态应力与带速度贡献的应力分开。见 [Atoms 接口](https://docs.ase-lib.org/ase/atoms.html)、`manual:M06-9d0e5128039cece7fbfa@12`。缺失应力标签应掩蔽或明确零权重，不能造一列零应力。见 `manual:P02@2`。

## ML13 · 同一批预测怎么会有三种能量 RMSE，力误差又该怎样加权？

检索词：RMSE eV/atom 每胞 sqrtN force component vector 力分量 力向量 按帧平均 合并分量 帧等权 加权方式 bulk_amo bulk_cryst GAP-17

用 `dataset:cam7453@meta` 的[剑桥存档](https://doi.org/10.17863/CAM.7453)复查时，按 `case:gap17-test@meta` 对应复核记录的 SHA-256 校验 `E_F_tests/test_das` 中的文件，再对齐 `split_test.xyz` 与 `E_das.txt`。第一帧 64 个原子，参考 −9938.155813 eV，预测 −9934.0883271 eV，参考减预测为 −4.0674859 eV。除以 64 得 −0.06355447 eV/atom，除以 8 得 −0.50843574 eV。三者各自先变换每帧残差，再平方、跨帧取平均和开方。

450 帧等权复算分别为 3.124609 eV/胞、0.046136 eV/atom、0.366077 eV。不能先算总 RMSE 再除平均原子数。若局部误差近似独立且均值为零，方差近似随原子数增长，除以 √N 可减弱这种尺度效应。若每个原子有共同偏差，残差可随 N 线性增长，就应按组成和尺寸分层。见 `paper:P12@9`、`case:gap17-test@1`、`case:gap17-test@2`、`case:gap17-test@3`。

力表 `F_das.txt` 首帧首原子三行中，和 XYZ 对应的参考值在第六列。参考减第五列预测得 (−0.28347, 0.96509, −3.17641) eV/Å，向量模约 3.33187 eV/Å。第七列已经是分量残差平方。对全部 85,011 个分量均方开根得 1.082247 eV/Å。按 28,337 个原子取向量残差的均方根得 1.874506 eV/Å。三维、等权、掩码相同才相差 √3，MAE 不遵循这一关系。记第 i 帧分量残差平方和为 Sᵢ，原子数为 Nᵢ。等分量权使用 `√[ΣSᵢ/(3ΣNᵢ)]`，大帧权重更高。若希望每帧等权，用 `√[meanᵢ(Sᵢ/(3Nᵢ))]`，原件另算得 1.031460 eV/Å。见 `case:gap17-test@4`、`case:gap17-test@5`。

还要问清开方在平均前还是平均后。同一批数据先对每帧开根再算术平均，`meanᵢ[√(Sᵢ/(3Nᵢ))]` 得 0.975997 eV/Å。平方根是凹函数，该均值不会超过上面的 1.031460。前后两种帧等权统计和全体分量合并统计都可以报告，不能混用它们比较模型优劣。

从原始 config_type 分层，340 帧 bulk_amo 和 44 帧 bulk_cryst 的每原子能量 RMSE 分别约 0.04972 与 0.00302 eV/atom，另有 66 帧 surf_amo。部署到晶体还是无定形表面会影响应关注的误差。仅汇报全局平均会隐藏这种差异。

## ML14 · 训练一轮后力变好、能量变差，怎样调整损失而不混淆单位？

检索词：loss weights E F stress Huber force_loss_weight start_pref_f DeePMD SevenNet 微调学习率 EMA

先把一批数据的每个未加权损失和权重乘积单列。若采用 `L=w_E mean[(ΔE/N)²]+w_F mean[(ΔF分量)²]`，后者平均分母要明确是全部分量数还是先逐帧再平均。算例中能量 RMSE=0.02 eV/atom、力分量 RMSE=0.2 eV/Å，等数值权重时两项为 0.0004 与 0.04。仅把能量从 eV 改为 meV 就让该项数值放大 10⁶ 倍。让两项数值相等也不保证梯度贡献相同。

先按物性要求分别设能量、力、应力可接受误差。用误差除容限形成无量纲残差，作为权重试验起点。随后固定组划分与计算预算，比较各项的独立验证误差和梯度规模。吸附排序要看相对能差，动力学要查大力尾部，变胞计算另验应力。发现异常标签先回到 ML12，不能只用稳健损失把它们压低。

[SevenNet 示例](https://github.com/MDIL-SNU/SevenNet/blob/main/example_inputs/training/input_full.yaml)标注应力损失采用 kbar，给出的权重不能迁移到另一单位或归一化。[DeePMD 输入说明](https://docs.deepmodeling.com/projects/deepmd/en/stable/train/train-input.html)对 `loss[ener]` 分起始和末端权重，应记录训练进度对应的实际值。MACE 常规微调与多头回放的示例学习率分别为 10⁻³ 和 10⁻⁴，适用条件是指南中的模型与训练策略。若恰在切换损失阶段出现能量跳变，用恒定权重和同一检查点做对照，避免再同时改学习率。见 `manual:P06@0`、`manual:P09@140`、`manual:P03@2`。

## ML15 · 增大截断半径真的能解决外推误差吗？显存不足怎么取舍？

检索词：MACE r_max cutoff message passing receptive field CUDA out of memory 长链 支化 局域环境

区分单层邻域和经多层传递的信息范围。两层、每层 3 Å 的局部图，可经中间原子传递到相距最多约 6 Å 的一部分节点。若中间没有连边，这并不等价于 6 Å 的直接邻居图。对近似均匀的三维体系，平均邻居数约随 r³ 增长，5 增至 6 Å 时边数约乘 1.73。实际显存还受通道数、批内原子数和反向传播影响。见 [MACE 截断说明](https://mace-docs.readthedocs.io/en/latest/guide/training.html)、`manual:P02@0`、`manual:P02@2`。

先按构型统计原子数、最大邻居数和边数，复核是否由单个超大晶胞或异常短接触导致 OOM。可先降低批大小、按结构规模调整批次，记录每轮更新次数与损失归一。若必须改截断或通道数，按新模型重验，不能把改图后的检查点当成原模型无缝续训。`manual:P01@12` 给出的 4–7 Å 是特定文档中的候选范围，显存不足不构成确定物理半径的依据。

区分“局域环境没有覆盖”和“相同局域环境、不同远场下目标力有系统差别”。前者先补不同配位、支化或压缩构型，后者用成对结构检验增大半径或显式长程项的必要性。[链长外推研究](https://doi.org/10.1021/acs.jctc.6c00365)在其烷烃体系看到力误差到己烷附近趋稳，但支化和环状体系仍更难。不能把六个碳当作其他体系的训练长度阈值。见 `paper:PMC13374000@42`。

## ML16 · 委员会意见一致，能自动放行 MLMD 吗？

检索词：committee disagreement force uncertainty 主动学习 漏检 误差校准 MACE MLMD candidate

用相同参考、模型头、元素表、单位和构型计算，先明确分歧的聚合方式。项目 MACE 委员会按各模型力的平均推进，在报告步计算 `s=maxᵢ √[Σₘ‖Fₘᵢ−平均力ᵢ‖²/M]`。这与按分量标准差、所有原子平均或用 M−1 作分母的数值不同。两个模型给一个原子的 x 力为 1.0、1.2 eV/Å，其余分量相同，该原子分歧 0.1 eV/Å。若真实 x 力为 2.0，均值误差仍有 0.9 eV/Å。共同训练偏差会让委员会一起犯错。方法依据见 `paper:PMC10766548@5`，系统低估误差的实例如 `paper:PMC13188420@68`、`paper:PMC13188420@75`。

先留出带独立参考标签、涵盖拟部署温压与构型的校准组。设可接受的实际力误差上限 ε，对候选阈值 τ 同时报两种比率。漏检率为“s<τ 且真实误差>ε”的数目除以所有超差样本数。放行风险用同一漏检数除以所有 s<τ 的样本数。分母为零时报告未估计。按体系大小分层，因为最大值受原子数影响。另留独立测试验证所选阈值。

若高分都来自同一短时碰撞，先查几何与势域，再按时间间隔、环境差异和预算去冗余。低分区也抽样做参考计算以发现盲区。分歧属于筛选量，不能代替实际标签、瞬时最大力或能量守恒检查。报告频率不足以捕获的异常应另外处理。

## ML17 · 加了一批主动学习数据，如何证明迭代有用？

检索词：active learning GPR acquisition DFT labels replay 负迁移 验证集 漂移 数据预算

循环开始就锁定评价域和独立组。记录候选来自哪个模型、结构和轨迹，哪些已有近重复，以及本轮可承受的参考计算数。优先把预算分给“可能影响结论且能获得可信标签”的候选。若目标是筛低能构型，纯高不确定度可能不断挑到远离目标的解离片段。应保留低能、有代表性和探索性子集，并用同预算随机抽样作对照。见 [OER 主动学习示例](https://github.com/minhee2043/AL_OER/blob/f7200df57b894d3ca92ad394336bd916ca5964af/examples/active_learning_cycle.ipynb)及 `manual:oer_active2-f8cf1afb91f44777564e@0`。

若 20 个候选中 15 个参考作业收敛，3 个失败、2 个待回收，训练增量至多 15 个。仍需去除标签错配和重复，另列失效率及失败区域。追加训练数据后保留原验证和测试字节，按母轨迹检查新标签是否污染它们。只完成筛选时报告候选数，只有完成参考、训练、重载与独立复评后才讨论模型改进。

在同一验证构型上逐对比较父子残差，按独立母结构或轨迹汇总。若新环境误差下降而原域恶化，先核对参考漂移，再对照旧数据回放或多头训练。可按每个新增有效标签、每单位参考成本报告收益。[微调中的遗忘](https://mace-docs.readthedocs.io/en/latest/guide/finetuning_guidance.html)见 `manual:P03@2`。多轮反复用于选模的验证集已经参与开发，最终泛化仍需另测。

## ML18 · 同一模型名的误差对不上，或静态精度好但轨迹崩溃，怎样追查？

检索词：checkpoint 模型版本 训练种子 重现性 test uncertainty SOAP unstable MD 误差追溯

先冻结可重复的一帧，再扩到整套评价。核对权重散列、模型头、能量偏移、精度、原子映射、输入与预测文件、参考理论和掩码。碳势教学笔记本保存的每胞 RMSE 为 3.217 eV，DAS 存档为 3.124609 eV。另从 `dataset:mlip7675642@meta` 读取 `demo-error-scaling.ipynb` 保存的表头和前两行，按原子数和显示至六位小数的参考能量与 `dataset:cam7453@meta` 中 `E_das_train.txt` 比对。两条记录都是 48 个原子，在训练表中分别唯一匹配第 824、825 帧。示例预测减 DAS 预测分别为 +0.49729363 eV 和 −0.00225529 eV。若几何确实一致，单一每原子平移无法同时解释这两项差值。原始带预测标签的几何缺失，仍不能确定哪套权重造成测试差异。见 `case:gap17-notebook@0`、`diagnostic:gap17-versions@4`、`diagnostic:gap17-versions@5`、`diagnostic:gap17-versions@6`。

再分开三种变动。相同模型和输入跨设备重算查实现差异。同一划分多种子训练查优化波动。多次独立分组划分查样本选择敏感性。[PyTorch 可重复性说明](https://docs.pytorch.org/docs/2.9/notes/randomness.html)见 `manual:torch@0`、`manual:torch@1`。[一项分子基准](https://doi.org/10.1093/bib/bbaf147)做三次训练并各自按验证表现选模，报告 ROC-AUC 均值与标准差。这类统计不能直接解释为新材料的预测区间。见 `paper:PMC11982020@76`。

最后按部署物性验证。硅压缩对照中，SOAP 与固定环境压参考及同压力参考的相似性有不同定义，候选势可出现错误转变甚至轨迹失稳。见 [原文图 7](https://arxiv.org/abs/2211.12484)与 `paper:P12@13`。先用相同起点检查短时力、邻居更新与时间步，再比较结构分布、转变区间和独立副本。若静态误差过关但动力学指标失败，只保留已验证的静态用途。

## ML19 · KNN 补值时，为什么同一个样本的两列用了不同邻居？

检索词：scikit-learn sklearn KNNImputer nan_euclidean 缺失值 空列 距离权重

scikit-learn 1.10.0 的 `method:scikit-learn.sklearn.impute.KNNImputer@0` 只概括近邻插补。实际按待补列筛选训练集中该列有观测的候选，再按共同观测的坐标求距离。若总维数 p、共同可用维数 m，`d²=(p/m)Σ共同坐标(x−y)²`。没有共同坐标时距离未定义。见 `manual:L01-9473d4f8d5fc838f72be@0`、`manual:L01-12f377458893fa312f0f@4`。

复算[手册四行例子](https://scikit-learn.org/stable/modules/generated/sklearn.impute.KNNImputer.html)，首行 (1,2,缺) 到 (3,4,3)、(缺,6,5)、(8,8,7) 的距离平方依次是 12、48、127.5。取两个邻居等权平均，第三列填 4。反过来第三行补首列时，最近的是第二、四行，首列填 5.5。见 `manual:L01-d9d1a092aa2e6a68a368@0`、`manual:L01-d9d1a092aa2e6a68a368@1`。

如果该列有训练观测却没有可用距离，检查是否回退到训练列均值。全空列另查 keep_empty_features 和下游列名。物理单位跨度很大时先在训练折内确定缩放，按来源模拟遮盖已有值检验补值误差。无法计算的目标能量不能当普通描述符插补后充作参考标签。

## ML20 · DBSCAN 的 ε 设为构型容差，为什么同簇两点仍可相距很远？

检索词：DBSCAN eps min_samples 噪声点 构型聚类 去重 连锁效应 sklearn

`method:scikit-learn.sklearn.cluster.DBSCAN@0` 支持输入特征或距离矩阵。scikit-learn 1.10.0 的 `manual:L01-1fc4685718a626ed3173@0` 说明 ε 约束局部邻域，min_samples 在无权情形包含自身。[原例](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)的六点取 ε=3、min_samples=2，(8,7) 与 (8,8) 彼此仅距 1，含自身恰有两点，能单独成簇。孤立的 (25,80) 标为 −1，见 `manual:L01-1fc4685718a626ed3173@2`。

自算反例中，一维坐标为 0、0.09、0.18，ε=0.10，min_samples=2。中间点将两端连通，即使两端相距 0.18 也属于同簇。若目的是选代表构型，检查每个成员到代表的距离。若要求所有成员两两相近，还要查簇直径。多个 −1 只表示各自属于噪声，不能把它们合并成一个重复组。处理轨迹时检验减稀后核心点是否仍成立，避免采样频率主导密度。

## ML21 · 回归留出一组后 R² 为零，是预测失败还是标签恒定？

检索词：r2_score force_finite NaN 负无穷 常数标签 分组评分 sklearn

按 `R²=1−Σ(y−ŷ)²/Σ(y−ȳ)²` 先查分母。`method:scikit-learn.sklearn.metrics.r2_score@0` 对应[回归评分接口](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html)。scikit-learn 1.10.0 原例真值为 3、−0.5、2、7，预测为 2.5、0、2、8，残差平方和 1.5，离均差平方和 29.1875，复算约 0.9486。见 `manual:L01-381a15bc04afe62d83f7@0`。

若同一材料组三个真值均为 2，完全预测正确时是 0/0，预测有误时分母仍为零。默认 force_finite 将两种评分分别替换为 1 和 0，显式关闭后才看到 NaN 和负无穷。单样本另属未定义情形。见 `manual:L01-381a15bc04afe62d83f7@1`。保留各组样本量、标签方差和原单位 MAE。汇总所有折外预测后算出的 R² 包含组间差异，不能替代组内排序验证。

## ML22 · XGBoost 提前停止后，换接口预测为何发生变化？

检索词：XGBoost Booster.predict best_iteration early_stopping_rounds iteration_range QuantileDMatrix max_bin

XGBoost 3.4.2 的 `method:XGBoost.xgboost.Booster.best_iteration@0` 与 `method:XGBoost.xgboost.Booster.predict@0` 要结合接口读。标准训练有多个验证集合或指标时，检查最后一个集合和最后一个指标。早停所得模型可能仍含最佳轮之后的树。原生 Booster 默认使用完整模型，sklearn 封装在早停后默认采用最佳轮。见 `manual:L06-a5d4e104dbdfdad792c6@22`、`manual:L06-a5d4e104dbdfdad792c6@28`、`manual:L06-a5d4e104dbdfdad792c6@38`。

best_iteration 从零计。若为 37，在原生预测中指定 `iteration_range=(0,38)`。轮数与树数不同。[预测文档](https://xgboost.readthedocs.io/en/stable/prediction.html)的三分类、每类四棵并行树示例中，取前两轮会使用 2×3×4=24 棵树，见 `manual:L06-76ec274debd125a3ee18@2`。

先固定同一输入的列顺序和模型文件，对比完整模型、指定最佳范围与封装输出。仍不一致时核查原始分数和概率是否混用。若使用 QuantileDMatrix，还要将验证集的 ref 指向训练矩阵，并让建矩阵和训练的 max_bin 一致，见 `method:XGBoost.xgboost.QuantileDMatrix@0`、`manual:L06-a5d4e104dbdfdad792c6@8`。

## ML23 · LightGBM 调低最小叶样本数，为什么稀有描述符仍不参与分裂？

检索词：LightGBM Dataset feature_pre_filter min_data_in_leaf num_leaves 分箱 特征预筛选

LightGBM 4.7.0 的 `method:LightGBM.lightgbm.Dataset@0` 只给类名。`manual:L07-8a2fc5dfe60ad710c8c5@0` 与[参数说明](https://lightgbm.readthedocs.io/en/stable/Parameters.html) `manual:L07-595b919bed07bef745a8@16` 说明数据构建时可以按最小叶样本数预筛选无法切分的特征。复用已经构建的 Dataset 再降低限制，可能无法恢复候选特征或直接遇到参数错误。

算例中 1000 条结构仅 12 条有某种配位。按计数粗查，阈值 20 时单独分出 12 条会受限。改成 8 测试时重新构造 Dataset，或从首次构造前就关闭 feature_pre_filter。固定分组、分箱与种子，再看分裂是否出现。该阈值按 Hessian 近似，不能保证每叶实际条数，见 `manual:L07-595b919bed07bef745a8@6`。

逐叶生长可能形成深分支。`manual:L07-ad428962ec909ff72651@0` 的例子在深度 7 时讨论把 127 叶降至 70 或 80。对上述稀有环境还要检查它来自多少独立母体系，单一体系的 12 条近邻帧不足以支持可迁移的分裂。

## ML24 · SHAP 全局排名很高，为什么不同材料家族的效应方向相反？

检索词：SHAP shap.plots.bar Explanation cohorts mean absolute 局部贡献 分组抵消

本地 SHAP 页面标记 latest，未给固定发布号。`method:SHAP.shap.plots.bar@0` 和 `manual:L02-78e72c353835fc807b91@0` 区分单行解释与多行汇总。[官方示例](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/bar.html)对多行取各特征贡献绝对值的均值，见 `manual:L02-457d81434811e3b0e6f2@0`。

算例中同一输出、同一背景下某特征在两类材料各两行的贡献为 +0.4、+0.2 和 −0.3、−0.3 eV。全局重要性是 0.30 eV，有符号均值却为零。若前一类占 90%，有符号均值会变为 +0.24 eV，方向变化可以仅来自样本比例。

按预先确定的材料家族切分同一 Explanation，核对行 ID、输出维度和各组样本数，分别报告平均绝对贡献、有符号分布和特征取值范围。见 `method:SHAP.shap.Explanation.cohorts@0`、`manual:L02-ba140a0d7a9d41067da4@2`。换背景后先核对基线，避免把参考分布变化解释成机理翻转。

## ML25 · 同样是 0.00 V 和能量非空，为什么训练样本数会多出一批？

检索词：NRR 标签清洗 缺失偏压 bias AEM_NRR 终态能量 异常值 选择偏差 数据泄漏

快照 73 的两份 JSON 共 6,382 个可见对象。逐个核对来源状态、终态能、当前能、单位和偏压，6,310 条被来源标为收敛。余下 72 条中有 71 条仍带数值型当前能。如果仅以当前能非空筛选，会留下 6,381 条，混入 71 个未收敛对象。`diagnostic:nrr-8616edf37904d431a893@meta` 是其中之一。`diagnostic:nrr-9c3d2d0d3a0a0d5f0d0d@meta` 的 ReO3_110 虽有 0.0 偏压，当前能和单位字段都缺失，终态能仍为字符串 “None”。

另有 105 条未给偏压。例如 `case:nrr-4444c8910c3f2f0fa769@meta` 对应体相 W，`case:nrr-6977036f77af84dad0e6@meta` 对应体相 Fe₂Mo₆S₈。两者都有来源标记收敛的能量。把缺失偏压补成 0.0 会把此类体相参照混入零偏压样本。保存“缺失”“数值零”“非零”三种状态，按体系角色分表。只在参照定义允许时把体相用于相应差分。

用 `python3 -B guide.py --extract diagnostic:nrr-9c3d2d0d3a0a0d5f0d0d` 检查该对象的字段与字节定位。通过上述筛查仍须对齐构型、参考态及能量定义。比较不同偏压时列明每组原始分母、未收敛数和有效配对数。
