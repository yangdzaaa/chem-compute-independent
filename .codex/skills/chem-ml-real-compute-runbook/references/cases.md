# 快照 73 既有 AI 审阅笔记，待人工确认

## 分组回归解释的背景对照与重载

在 [Local batches and paired screening](../SKILL.md#local-batches-and-paired-screening) 的 `tree-shap` 示例中填入原分组回归请求和待解释的折外样本 ID。先按默认的 `tree_path_dependent` 运行，再将 `request.tree_shap_background` 改为 `training_interventional` 重跑。保留相同模型、列顺序、划分和样本。比较目标单位下的预测、基线和带符号贡献。第二次调用从当前训练折按种子和样本 ID 摘要排序，取前 100 行内等权计入背景，返回成员与所选列数值的摘要。校准、测试和本折留出行不进入背景。TreeExplainer 的 interventional 计算可组合原数据里未同时出现的描述符。共线变量应结合训练折相关组、联合置换、消融及跨金属留组结果解读。两套归因和已知机制的干预结果分别报告。 [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [Lundberg 等](https://doi.org/10.1038/s42256-019-0138-9) · [Aas 等](https://arxiv.org/abs/1903.10464)

XGBoost、LightGBM 和 CatBoost 的局部解释用 `local_attribution="native_tree_shap"`。对应列沿用训练折选出的有序特征，保存原训练回执及两份独立摘要。部署模型复核用 `scope="training"` 或 `scope="independent_test"`、`replay_model=true` 和原模型摘要。查看 `local[].portable_replay.max_component_difference` 和加和残差。折外解释取各折各自的模型，最终模型重载只复核最终模型。有外部依赖、模型摘要或版本失败时，使用训练时的版本和原始已绑定回执。对 `explanation_shap_budget_exceeded` 减少局部样本，随机森林也可改为 `tree_path` 后重新绑定分析摘要。 [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html) · [LightGBM Booster](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html) · [CatBoost ShapValues](https://catboost.ai/en/docs/concepts/shap-values)

对未见材料，给 `candidate-explanation` 示例添加 `request.candidate_explanation.domain_policy="supported_only"`。超出或缺少描述符适用域证据时，保留行、来源、单位和诊断，省略该行点预测和贡献。任一端被拒绝则候选对差值也被拒绝。排序需要完整诊断候选集，使用原有诊断模式。随机森林候选使用重载树路径贡献。Boosting 每个分析池最多 32 个候选，使用原生贡献，候选对须放在同一池。保留整个有序池，用 `expected_analysis_sha256` 跨页，再用 `expected_page_sha256` 绑定 JSON 导出。模型预测及重载一致性属于模型证据，新材料误差和科研资格需要独立参考。

检查每行的 `algorithm`。对最多四个入模列的 interventional 解释，使用同一背景上的精确联盟枚举核对原生贡献。差异超过数值容差时，`exact_coalition_fallback` 返回精确枚举值并保留原生残差。较宽模型的原生结果若加和失败，整项拒绝。可改用 `tree_path` 或复核原训练与背景。局部 `joint_contributions` 是各组内单列贡献之和。重叠组各自呈现，不能相加当成总贡献。 [SHAP ExactExplainer](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html)

在 `tree-shap` 示例的 `request` 添加 `include_shap_interactions=true`，保留默认的 `tree_path_dependent`，最多提供 16 个样本及 16 个入模列。用当前 `ml_train_evaluate_predictions` 的完整 schema 校验后提交。查看 `local[].shap_interactions`。每对为对称矩阵中的一个非对角项，与对角项和基线相加时计两次。XGBoost 和 CatBoost 用各自的交互 API，LightGBM 用 SHAP TreeExplainer 的路径统计，行和对照 LightGBM 原生贡献。所有库都对照预测总和。遇到未通过校核或依赖不足时仍可读已校核主贡献及交互失败原因。交互和联合贡献刻画拟合模型，物理耦合需独立验证。 [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [CatBoost 交互接口](https://catboost.ai/docs/en/concepts/python-reference_catboost_get_feature_importance)

先通过同一公开工具运行 `optuna-grouped-tuning`，再把完整训练请求作为 `tree-shap` 示例的 `request.regression`。同时提交 `regression_receipt` 和独立留存的 `expected_regression_receipt_sha256`。每折用原最佳参数重拟合并核对原回执预测，查看 `fold_reports[].tuning_replay`。最终模型用于独立测试和新材料排序时，与 `expected_artifact_sha256` 一起校核。消融、训练标签负对照和候选排序比较固定所选参数。换留出轴需先在该轴单独训练并提供对应回执。若只有折外回执，启用 `export_model=true` 重新训练可产生最终模型。保留训练回执中的 `tuning_checkpoint` 和 `tuning_checkpoint_sha256`。若检查点或折次不匹配，重新读取同一训练的完整回执。`best_mean_inner_fold_group_macro_mae` 为各内层折的分组等权 MAE 的均值，单位沿用训练目标。 [Optuna Study.best_trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html#optuna.study.Study.best_trial)

在候选上下文提供归属金属 `element` 可查看 `element_support`。已声明且未出现在最终训练折的元素会触发外推诊断，`supported_only` 会省略其预测和贡献。需要同母体对照时，给对应 `pairs[]` 加 `require_shared_parent=true`，用电子数据集绑定的母体、材料及不同计算身份检查配对。母体缺证时仍可审阅点预测差及加和，属于模型结果。需要无量纲的同单位比值时，给对应 `ratios[]` 加 `same_unit_only=true` 并按分母单位设置最小绝对值。排序报告中的 `boundary_before` 与 `boundary_after` 给出第 k 与第 k+1 名的分差和近边界候选。按材料重采样区间描述固定候选池的成员变动。

做调参模型的跨留出轴比较时，用同一有序输入另跑训练，设置 `leave_out_by="parent_id"` 和 `folds=null`。解释请求添加 `comparison_holdouts=["parent_id"]` 与 `comparison_tuning_receipts.parent_id={receipt, expected_sha256}`。摘要或拟合结果不符会保留主分析并将该对照标为 `blocked`。修正回执后通过 `detail_holdout="parent_id"` 检查该轴成员。局部 `training_overlap` 给出两次拟合共有的训练行数，多轴贡献差可能共享训练证据。CatBoost 的原生交互边框使用模型截距，预测加和使用原生 ShapValues 的路径期望。需要导出局部交互和候选解释时用 `export_format="json"` 并绑定页摘要。

默认精简排序返回近边界间隔和候选数。需要近边界候选的有序 ID 时，设置 `include_ranking_boundary_members=true` 并沿用 `expected_analysis_sha256`。详情有自己的页摘要，导出时绑定详情页的摘要。

局部 SHAP 或路径贡献较多时使用 `local_offset` 和 `local_limit`，响应中的 `local_page` 与总体 `analysis_sha256` 绑定。分组误差、效果和候选池沿用各自的页游标。需要跨 MCP 进程复用不可变分析时设置 `cache_scope="cross_process"`，并确保当前进程使用同一 `CHEM_COMPUTE_EVIDENCE_ROOT`。首次响应给出 `cross_process_miss`，后续进程返回 `cross_process_hit`。缓存只保存完整分析，不保存页视图。损坏、超限或不完整 JSON 会被丢弃并重算，失败项不会写入缓存。模型、数据、单位、参考态和留组摘要仍在分析哈希中校核。

固定多个已导出的最终模型时，在 `candidate_explanation.multi_model_ranking.models` 中为每个目标提供唯一名称、完整 `artifact`、`expected_artifact_sha256` 和 `direction`。候选必须使用相同的有序特征列和单位定义。响应保留每个目标的 target、label reference、unit、selected features、leave-out 轴、域状态及最多 32 个 boosting 局部贡献，随机森林可对整个候选池重建路径贡献。`objective_conflicts` 给出共同候选的排名相关、次序冲突和 Top-k 重叠，`pareto_front_ids` 只在每个目标的已声明方向上做非支配排序，不进行不同物理单位的加权合成。`target_reference_conflict`、`outside_objective_support` 和 `single_objective_only` 都保留可用目标的结果及失败原因。跨金属、材料或母体的解释仍通过主请求的 `comparison_holdouts` 和各自调参回执验证，`stability.holdout_axes` 用于核对模型是否来自相同留组协议。模型内贡献属于拟合模型行为，目标间冲突需要共同参考态和独立标签解释。多目标排序的适用性上限是候选池和训练域内的模型诊断，不能代替多目标实验或 DFT 资格。

先运行 `multiobjective-fit` 与 `multiobjective-selection` 示例。把经 `bundle_sha256` 核对的模型包中的 `models.<目标>.artifact` 和 `sha256` 分别填入解释请求的 `multi_model_ranking.models`。另用对应单目标训练回执绑定主分析。要核对推荐依据，在 `multi_model_ranking.selection_receipt` 提交原 `plan`、独立保留的 `expected_sha256` 和原顺序的 `rows`。解释端核对池的向量、来源和预算输入摘要、目标模型摘要与入选点预测。查看 `selection_evidence` 中实收的 Pareto 层、选择分数和成本。它未重算预算策略、区间覆盖或实验结果。回执或池变更时，以原输入重试；`blocked` 仍保留独立计算的解释。

在 `candidate_explanation.pairs` 指定需要复核的候选对。对各目标检查 `candidate_pair_tradeoffs` 的右减左差值、目标量纲、参考态、基线差、分项贡献及残差。明确方向后，正的 `degradation_right_relative_to_left` 表示右侧较差。Pareto 关系按点预测的精确方向判定；`models[].degeneracy` 只记录目标单位下的近简并。一个目标失败时仍可查其余目标，缺失目标不可形成完整 Pareto 前沿。仅在同一目标定义和参考态下用 `relative_decomposition_limit` 选择至多 512 行做模型间差分。用 `relative_offset/relative_limit` 翻阅，保留分析摘要和该页摘要。秩冲突率以两目标均无并列的候选对为分母。 [SciPy Kendall tau-b](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html)

`training_interventional` 的默认背景仍是当前拟合训练集最多 100 行。设置 `background_rows` 与 `background_comparison_seed`，可在同一已拟合模型上重抽同样大小的背景，复核共享行数、背景摘要、基线差和贡献变化。查看 `explanation_stability` 中的共线组、测试域越界和盲组重叠，及 `local[].holdout_stability` 的跨折差异。背景扰动与训练重拟合是不同诊断。同一负载中每个候选的比较解释来自拟合模型；因果或外部预测精度需要独立证据。 [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

两目标且无候选消融时，可检查最多 10,000 个候选。大池用 `candidate_offset/candidate_limit` 获取点预测、域和排名；用候选对指定需要贡献的行。目标单位和参考态保留在目标记录，精简回包以计数代替整池前沿 ID。对多页结果可显式使用 `cache_scope="cross_process"`，缓存完整分析每条最多 16 MiB，同锁前缀保留最近写入的两条。缓存命中会核对键、结果摘要与方法版本。缓存损坏可同请求重试，`cache_policy="discard"` 逐键移除并重新计算该次结果。过大的完整分析每页可重算，页校验仍有效。

## review:R15 · 数据泄漏与特征预处理

scikit-learn 文档要求先划分数据，再用训练集拟合变换，并用该变换处理训练与测试输入。特征选择若先用全体数据拟合，同样会泄漏信息。

**适用限制**　交叉验证时每折独立拟合，保留最后的外部测试集。流水线能管理拟合顺序，仍须检查同一分子、构型族或轨迹帧是否跨集合。

定位 2026-12-13 / R15 · DOI 未登记

文件 `integration/objects/c8/c8b1c2027b1926afb3949dac105a07542072d7720411547d15a25aa226cc2af7` · 记录指纹 `18069a7f62949cd25c90737c8d060e504a33734211f97694cce3d32bb0c3eb64`

用 `python3 -B search.py --mode lexical --action trace review:R15 --json` 核对绑定来源。

## review:R16 · AIMNet2-Pd 的溶剂参考

所存模型指南将 AIMNet2-Pd 列为含 THF 的 CPCM 隐式溶剂效应的例外。该设定随模型给出，不能沿用多数 AIMNet2 模型的真空假设。

**适用限制**　先核查权重版本、元素和体系类型，再判断目标环境是否相符。叠加溶剂校正前检查是否重复，其他溶剂的适用性须另验。

定位 2026-12-13 / R16 · DOI 未登记

文件 `integration/objects/b4/b40758c263d8fe0cb8c8579de997bca8dda1b852f5612f130e5e516fcf5d2344` · 记录指纹 `8d726b764499a14dd5cd24049343a6b0af6c63b425bd6a2d7f76b89987f68a8e`

用 `python3 -B search.py --mode lexical --action trace review:R16 --json` 核对绑定来源。

## review:R23 · 机器学习势的内部和外部验证

预印本图 5 将同一参考库内的 k 折验证与另行构建的外部测试集分开。独立测试集可能来自不同于训练构型的分布。

**适用限制**　记录构型生成途径、训练集重叠和误差分组。独立测试不自动保证分布外覆盖。此处定位到预印本，尚未逐段核实期刊版。图示未规定通用的误差阈值。

定位 2026-12-13 / R23 · DOI 未登记

文件 `integration/objects/a2/a2fde9e13952f69e76a13ddd45b71149bb45e466e053092537d74d23bc3cbba7` · 记录指纹 `e0b5eaba8bdafefbfd9ae861915dfd606372166c05f73f4aeb597b41e1508d4d`

用 `python3 -B search.py --mode lexical --action trace review:R23 --json` 核对绑定来源。

## review:R36 · 短链训练集的可迁移范围

作者发现，当小分子覆盖目标相互作用时，模型可在近似化学环境下外推。直链变成支链或环状会改变环境分布。

**适用限制**　分别按拓扑和链长留出，核查能量和力。不能把烷烃的训练长度经验套到异质界面。

定位 Abstract (part 0) · Conclusions · ¶42 (part 42) · DOI 10.1021/acs.jctc.6c00365

文件 `integration/objects/06/06ad2e774985ec48ee0651901c074852db6b9384d516ced99bd37c3ea70c83c4` · 记录指纹 `a7430f2b7ffbc3bf71f7d683fe0404e93e489484f750f98fba116d77d372f5dc`

用 `python3 -B search.py --mode lexical --action trace review:R36 --json` 核对绑定来源。

## review:R50 · MLatom 预训练模型的适用域

文章说明不同模型和接口服务于不同性质，文中关于高精度近似的讨论明确涉及闭壳层有机分子基态性质。

**适用限制**　使用前核对模型权重、元素、电荷、自旋和目标性质。不能将基态验证结果用于双光子吸收或周期体系。

定位 Abstract (part 0) · Summary · ¶85 (part 85) · DOI 10.1021/acs.jctc.3c01203

文件 `integration/objects/34/3438a53f4682805317b54b4f1444023a44af21128e7ff416f15224718aeb0618` · 记录指纹 `a2b0eaa1b71b78ec2eeb8bcbf938451a2c270ae9c1e381e188c9378dd060523f`

用 `python3 -B search.py --mode lexical --action trace review:R50 --json` 核对绑定来源。

## review:R76 · 分子性质模型在分布内外测试集上的表现相关性取决于拆分方法

论文将测试集拆分策略分开评估。摘要报告骨架拆分的分布内外表现相关系数约 0.9，聚类拆分约 0.4。Lo-Hi 拆分下传统模型、图神经网络及预训练图神经网络的系数分别为 0.19、0.16、0.26。

**适用限制**　相关系数描述模型表现之间的关联，不是单个模型的 ROC-AUC。模型选择必须对应预期应用域和拆分规则，不能拿随机或骨架拆分的高分替代目标域验证。

定位 Abstract (part 0) · Analysis of the Relationship Between ID and OOD Performance · ¶85 (part 85) · Analysis of the Relationship Between ID and OOD Performance · ¶86 (part 86) · Analysis of the Relationship Between ID and OOD Performance · ¶87 (part 87) · DOI 10.1021/acs.jcim.5c00475

文件 `integration/objects/85/85efbcbb44745d5b70991e217578f7144cf23ec894f32dcdb7f86ba20646387b` · 记录指纹 `a16bbacf214b1bb159eae8c2dcfd8a8bb3e4bbc26bee17fbdce93436262dc336`

用 `python3 -B search.py --mode lexical --action trace review:R76 --json` 核对绑定来源。

## review:R107 · 分布外分子属性预测的三次运行及不确定度

XML 原分类是 case-report。方法段描述三个随机种子的独立训练，每次以验证集选模型，再用测试集计算 ROC-AUC，报告均值和标准差。表 4 三列中 CSRL 均值分别为 75.58、71.32 和 69.39，最大与最小相差 6.19 个表内分值单位。

**适用限制**　三次训练的标准差不是测试样本置信区间。跨划分结果不能等同于配对独立重复，不能仅凭均值差宣称显著或推广到其他体系。仅核查评价协议与表内算术，未重训模型。

定位 Experimental setup · ¶76 (part 76) · Performance comparison · ¶81 (part 81) · DOI 10.1093/bib/bbaf147

文件 `integration/objects/46/46bc2bdba6ca9be215a990569da8c1a54b3d564bc7c08bf52f51e3eb7fa1ec1c` · 记录指纹 `1005e8e1706071f7bb5aab07ca659aac174006e37361d8134c92e29e22407131`

用 `python3 -B search.py --mode lexical --action trace review:R107 --json` 核对绑定来源。

## review:R112 · 碳势训练与测试样本的重复和剔除敏感性

按原子顺序、周期边界、晶胞、坐标核对 Cambridge DAS 存档，450 个测试构型中第 385、386、387 帧与训练帧 3519、3527 重合。排除后保留 447 帧，28,145 个原子。每胞能量 RMSE 从 3.124609 变为 3.121744 eV。保留完整原表，另报敏感性。

**适用限制**　相同原子排列与坐标命中只给出可确认重复的下界。未排除其他近重复、共享轨迹或母结构，也没有重训。这组数据不能直接证明目标体系的外部泛化。

定位 2026-12-13 / R112 · DOI 未登记

文件 `integration/objects/75/754f14d0933ebfc5957380019c2822db73e2ed5409c478c50405b4926eb278ab` · 记录指纹 `da9dc092c30e517789a3cb40e1d96f392c3203f20a5fd393ece098851b799f15`

用 `python3 -B search.py --mode lexical --action trace review:R112 --json` 核对绑定来源。

## review:R113 · 碳势示例中能量的归一化口径与预测版本差异

作者笔记本保存的每胞 RMSE 为 3.217 eV，剑桥存档预测复算为 3.124609 eV。说明性代码将每胞残差除以 √N，这与每胞除以 N 的每原子误差不同，存档测试对应 0.366077 与 0.046136。相同原子、分量等权时，力向量 RMSE 为分量 RMSE 的 √3 倍，MAE 没有此恒等式。

**适用限制**　尚缺 labelled-gap17-test-set.extxyz 原预测标签和生成它的模型配置。不能因统计量不同判定作者计算错误，也不能混用两组预测或把 √N 缩放当成每原子。

定位 2026-12-13 / R113 · DOI 未登记

文件 `integration/objects/3f/3fb6a31eb31ff96c37a830d83bc4e6c10b124c6b1f1bd01651df93bc8acd929b` · 记录指纹 `2aeb2b392f901da70bc3af2b81ba01d5e8277608e69b132ee18df9692b87480e`

用 `python3 -B search.py --mode lexical --action trace review:R113 --json` 核对绑定来源。

## review:R116 · 碳势示例的版本核查 · 预测标签与参考能量

按作者笔记本的训练过滤条件复得 1648 帧。示例前五行的原子数和六位小数参考能量分别唯一对应剑桥训练帧 824 至 828。示例与存档的五个预测值均有差异，例如第 824 帧相差约 0.49729 eV。同一 450 帧测试集的 D、DA、DAS 存档每胞能量 RMSE 分别为 29.088157、5.721393、3.124609 eV。两套 XML 的稀疏点数量相同，模型标识及系数不同。

**适用限制**　这五行是训练输出，无法代替原始测试标签。尚未确认逐原子几何、推理所用 XML 或软件设置。不能据此解释测试集误差差异或选定唯一权重。保留原始数据，不合并势版本。

定位 2026-12-13 / R116 · DOI 未登记

文件 `integration/objects/3a/3a6e22320a6731884bd130b7bea735af91bc0f97e953c658ebb36ec3adac74b5` · 记录指纹 `75bfd65ee6d32bf82f38837990d5d10512162a489cd61585f83a01d9595e20b4`

用 `python3 -B search.py --mode lexical --action trace review:R116 --json` 核对绑定来源。
