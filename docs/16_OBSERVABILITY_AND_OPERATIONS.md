# 任务观察与故障定位

## 查到已有作业

先用 `chem_compute_project_tasks` 找回项目、任务 ID、尝试和目标。默认状态查看使用 `chem_compute_project_status`。需要日志进度或中间结果时按需传 `include_progress=true` 或 `include_intermediate=true`。已有可用监控时复用监控事件。

## 按现象处理

- **提交返回中断或作业号未知**　用 `chem_compute_project_reconcile` 按原作业和目录核实。对账前保留现场。
- **队列已无作业**　核对调度器终态、退出码和程序日志。单次队列空结果不足以推断成功。
- **状态正常但解析失败**　定位[收集来源](08_ARTIFACT_PROVENANCE_CONTRACT.md)，检查文件是否齐全、计算段和格式是否匹配，保留原始输出。
- **需要续算或中止**　核对任务、具体作业和当前操作范围，按[恢复流程](MCP_DAILY_USE.md#找回中止和恢复任务)选择恢复或取消。
- **客户端与源码不同**　核对活动副本、启动路径和 schema 版本，按[安装说明](MCP_PORTABLE_INSTALL.md)验证。

远端操作与失败记录遵循[执行边界](14_REAL_COMPUTE_AUTHORIZATION.md)。
