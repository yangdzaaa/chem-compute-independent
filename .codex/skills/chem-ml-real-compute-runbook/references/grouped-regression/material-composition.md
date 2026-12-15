# 材料组成的原子分数加权描述符

选择 pymatgen_v1 解析含括号或小数占位的化学式，例如 Ca3(PO4)2、Li0.5Na0.5Cl。对元素 i 的计量数 nᵢ 定义 xᵢ = nᵢ/Σnⱼ。元素属性 p 的均值 μ = Σxᵢpᵢ，标准差 σ = √[Σxᵢ(pᵢ−μ)²]，极差为最大值减最小值。后者只依赖出现的元素。以 NaCl 的原子序数为例，均值为 14。对任意两个等量元素，某属性的标准差等于该属性极差的一半。计量数同倍放大时，这三种统计量保持不变，原子总数会改变。

七类属性包括原子质量、Pauling 电负性、原子半径、第一电离能、Mendeleev 编号、周期与族。编号和族的差距不具有能量意义。若提示 missing_element_property，核对元素和属性表覆盖。记录缺失原因，依科学方案统一去掉该属性或补充有出处的数据列后重做训练。不要只丢弃有困难的测试样本或把缺失值置零。

算例取 Matbench v0.1 的 matbench_expt_gap，按 chemical_system 把相同元素集合的不同计量比放在同一组。4604 条记录形成 3705 个组，留出 740 个组。组成统计不能区分同一组成的不同晶型、缺陷和制备历史。在具有原子结构的任务中，应独立核实结构来源和特征。

来源见 [pymatgen Composition 和 Element](https://pymatgen.org/pymatgen.core.html)、[Matbench 元数据](https://github.com/materialsproject/matbench/blob/main/matbench/matbench_v0.1_dataset_metadata.json) 和 [matminer 数据说明](https://hackingmaterials.lbl.gov/matminer/dataset_summary.html)。
