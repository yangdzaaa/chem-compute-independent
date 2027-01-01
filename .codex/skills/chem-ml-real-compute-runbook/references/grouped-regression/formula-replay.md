# 公式复算与带隙、溶解度实例

用 `ml-train/ml_train_evaluate_predictions` 的 `grouped_regression_v1`，按 SKILL.md 的 `sissopp-grouped-fit` 示例核对输入。对已有 SISSO++ 单描述符训练报告，在同级 `sissopp_inspection.report` 内指定报告路径、报告文件摘要、对应的输入摘要以及 `export_formula:true`，只导出 `partition:"final"`。保存完整的成功返回值为项目私有 JSON（内含原始标签），分别保留文件 SHA-256 和 `receipt.artifact_sha256`。这只证明公式与所给数值一致，不能证明外部搜索真的执行过。

仍调用同一工具。迁移项目时，将归档和新表放入当前 `project_root`，更新路径并核对文件摘要。使用 `request.operation="predict_grouped_v1"`：
- `artifact={receipt_path,expected_file_sha256}` 指向保存的 JSON；`expected_sha256` 是公式模型摘要。
- 对已归档的表格公式，可省去 `features`，由回执恢复训练列；显式传入时必须完整沿用原声明及顺序。`candidates={csv_path,expected_file_sha256,target,export_format:"csv"}` 指向另一个项目内 CSV，`target` 完整沿用原声明。
- CSV 含唯一 `sample_id`、每个特征及其 `<name>_unit` 列；表头顺序可变，单位不能更换。比如原力×距离示例可用 `distance_unit,force,sample_id,distance,force_unit` 和 `Å,1.25,p1,3,eV/Å`。不按显示公式的 x0、x1 自行重排或标准化，按 `receipt.candidate_table.formula_columns` 核对别名、单位和原列号。`required_for_formula_and_domain` 表示缺少公式输入；`required_for_domain_only` 表示缺少适用域判断所需的列（包括未入选列），两者都要补齐真实数据。核对 `receipt.symbolic` 中的表达式、列、单位和来源，以及 `candidate_table.export.content`。
- 本入口用受限算术表达式树；不执行任意函数，不解释外部缩放管线。SISSO++ 报告支持加减乘除、括号和数值系数，拟合截距要求目标无量纲，不支持任意多项原生模型或直接导入 Fortran SISSO 输出。训练时已导出的 PySR/SISSO++ 公式也可按同样的项目引用重开。
- 数值在训练范围内不代表联合状态在适用域内；复用留出记录与外部验证分开报告。以下历史实例说明解读方式，不是此接口的原生训练结果。

完整分组拟合已保存逐折预测或测试预测时，用 `grouped_parity_v1` 和文件引用（`receipt_path`、`expected_file_sha256`）读回；`scope:"out_of_fold"` 只看当折模型，`scope:"independent_test"` 只看测试点。此时不传公式摘要，不重算预测。仅有最终公式的归档没有折外预测。

如要复算最终公式在原留出样本的表现，把同一工具的请求改为 `operation:"grouped_parity_v1"`、`scope:"independent_test"`，将 `receipt_path`、`expected_file_sha256` 与 `expected_formula_sha256`（原 `receipt.artifact_sha256`）直接放在请求内，指定 `export_format:"csv"` 或 `"svg"`。此操作用最终公式复算测试点，不重拟合；若已保存逐点预测还会核对其一致性。残差为预测减观测，图表标明公式复算。最终公式不能代替折外模型；仅一个留出组时误差只作该组描述。

在项目的 [Matbench 实验带隙](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json) 划分中，按元素组合分组。SISSO 使用 12 个组成描述符生成 90 个一次和二次候选，每次筛选 6 列，五折选中两项。近似式为 E_g / eV = −0.527195 + 0.0445599 n ΔI + 0.00621461 G²。n 为元素种数，ΔI 为各元素第一电离能极差的 eV 数值，G 为原子分数加权族号。留出的 740 个元素组合共 921 个样本，MAE 为 0.90460 eV。此式没有带隙非负约束。遇到负值要报告原预测并核对适用域。

[ESOL 水溶解度](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) 按 Murcko 骨架分组。317 条留出记录共用一个空骨架组。三项公式的 MAE 为 0.75502 log10(mol/L)，涉及 MolLogP、MolLogP 与 TPSA 乘积和 Bertz 复杂度。即使这 317 条都能重放，也只能确认数值一致，无法估计跨多个新骨架的误差分布。

这两次使用既有数据划分。确认科学适用性还需未参与研究设计的新来源，并检查物理条件和实验单位。
