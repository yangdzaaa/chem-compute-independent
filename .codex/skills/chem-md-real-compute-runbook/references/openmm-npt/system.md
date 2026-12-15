# 周期水盒与溶剂化蛋白质

先选择与问题匹配的势和拓扑。TIP3P 与 SPC/E 的几何、电荷和非键参数随模型变化，跨模型切换需从新的体系开始。纯水使用 OpenMM 自带的水模型模板与 ForceField 定义，按目标立方盒大小填充。水分子数来自实际构建结果，不能由理想密度直接取整后假定。

对已含显式水和离子的蛋白质，先核对链、末端、质子化、缺失原子和配体参数。当前适配用 ff14SB 和 TIP3P，要求电中性、单帧 PDB 和有效周期盒。未匹配的残基模板需先补足化学信息。不要删掉配体或离子来消除模型错误。读取力场、结构和生成文件的哈希以复查版本。

体系生成采用 PME、刚性水和涉及氢的键长约束。立方盒的初始边长须大于两倍截断距离。NPT 中还需为体积收缩留出空间。出现截断超出半盒的异常时，检查最小盒尺寸、初始密度、应力、单位和最小化结果。缩短截断会改变数值误差，需要重新验证。

操作依据见 [OpenMM 模型准备](https://docs.openmm.org/latest/userguide/application/03_model_building_editing.html) 与 [力场和模拟参数](https://docs.openmm.org/latest/userguide/application/02_running_sims.html)。适用于 Chem Compute 的 openmm-preparation.v1。
