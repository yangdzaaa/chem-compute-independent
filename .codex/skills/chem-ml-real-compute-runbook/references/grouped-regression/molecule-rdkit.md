# 分子二维描述符与骨架外推

以化学实体为单位检查 SMILES。RDKit 解析并校验结构，移除原子映射编号后生成保留立体信息的规范 SMILES。CCO 和 OCC 不能跨组。互变异构体、盐型和质子化状态需要按实验条件另行核对。不要把溶液 pH、测量温度或盐型影响误归因于分子大小。

chem.compute.rdkit-2d.v1 逐行计算。MolWt 为平均分子量，ExactMolWt 采用同位素质量，TPSA 单位 Å²，采用不计硫磷贡献的设置。MolLogP 是模型估计的辛醇/水分配系数对数，与水溶解度是不同物理量。可旋转键采用 Strict。输入限制为最多 1024 字符且经解析后 1–256 个原子，不接受名称后缀或虚拟原子。失败时先定位行并检查价态、环闭合和 SMILES 列。

算例取 DeepChem 收录的 ESOL 实测水溶解度，按不区分手性的 Murcko 骨架分组。空骨架统一记作 ACYCLIC。GroupKFold(5) 第一折恰好留出全部 317 个无环分子，训练集有 811 个分子。该结果只检验这一种外推，不能据此评价所有新骨架。欲考察环系还要分别报告独立环系的外推误差。

来源见 [RDKit 解析](https://www.rdkit.org/docs/GettingStartedInPython.html)、[描述符](https://rdkit.org/docs/source/rdkit.Chem.rdMolDescriptors.html)、[MurckoScaffold](https://www.rdkit.org/docs/source/rdkit.Chem.Scaffolds.MurckoScaffold.html) 和 [ESOL 数据](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv)。
