# 更新记录

[项目首页](README.md) · [安装与升级](docs/MCP_PORTABLE_INSTALL.md) · [完整提交记录](https://github.com/yangdzaaa-afk/chem-compute-independent/commits/main/)

本页精选影响日常操作的主线变更。使用具体计算结果时，请记录实际运行版本。

## 尚未发布

### 使用与协作

- 新增[双语首页](README.en.md)、[可操作的结构示例](docs/GETTING_STARTED.md)和按领域组织的[引擎支持矩阵](docs/ENGINES.md)。
- [MCP 查询](docs/MCP_USAGE.md#工具发现与结果分析)支持分页发现、按需取回完整结果和状态增量续查。重复观察大型项目时，可沿用上一次返回的查询参数。

### 计算与分析

- [分子动力学](docs/ENGINES.md#分子动力学与增强采样)可以查询本地引擎及 OpenMM 平台，按模拟协议记录所选平台。Blue Moon 区间误差传播考虑共享梯度点的权重。
- [周期材料](docs/ENGINES.md#周期材料与电子结构)支持对比固定体积与准谐平衡体积的热输运张量。缺少可比输运数据时仍保留可用的准谐结果。
- [晶格 kMC](docs/ENGINES.md#反应网络与传质)可从滞后诊断查看有效生产块数，辅助判断采样相关性。
