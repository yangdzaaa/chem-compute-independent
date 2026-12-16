# 模型执行约定

[根 AGENTS.md](../AGENTS.md)维护项目范围、授权和交付规则。进入具体包时读取包内说明。[启动提示](../prompts/CODEX_START_HERE.md)和 Serena 的项目说明均从这里指向同一套流程。

- **开发**　先确认科研目标、当前 Git 差异和影响范围。按[科研经验调研与复用](23_OPEN_SOURCE_REUSE_POLICY.md)核对方法与真实案例，按[贡献指南](../CONTRIBUTING.md)复现、修改、验证和交付。恢复会话时优先复用已核实且版本仍适用的依据。
- **计算**　先用对应 MCP 工具。跨引擎查[编排技能](../.codex/skills/chem-real-compute-orchestration/SKILL.md)，具体操作查[日常指南](MCP_USAGE.md)。远端授权与后备路径见[执行范围](14_REAL_COMPUTE_AUTHORIZATION.md)。
- **恢复**　[压缩恢复钩子](../.codex/hooks.json)调用 `chem_compute_project_tasks` 的 `compact` 视图。核实项目、目标、任务和已发生的副作用，遵循用户最新适用指令。已有提交结果未知时先对账。
- **汇报**　说明用户可见结果、已验证与未验证内容和提交状态。禁止将历史计划当作当前任务或将旧记录视作新增授权。
