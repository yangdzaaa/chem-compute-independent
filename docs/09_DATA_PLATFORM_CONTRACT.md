# 项目记录、文件和服务

## 恢复时先找对数据

项目目录保存真实输入、计算与分析文件。任务记录维护任务身份、状态、尝试及收集来源，见[任务存储](../packages/chem_compute_ops/src/chem_compute_ops/project_task_store.py)。证据目录由 `CHEM_COMPUTE_EVIDENCE_ROOT` 指向仓库外的位置。安装目录只保存程序副本。

本机日常任务库由 MCP 环境中的 `CHEM_COMPUTE_TASK_AUTHORITY_DSN` 选择。开发回归使用[专用测试库](../CONTRIBUTING.md)。恢复前先确认连接目标与项目路径，切换存储设置不会自动搬迁项目文件。

## 可选服务

- 文件可选择本地、MinIO 或镜像。检索可选择本地、Qdrant 或对比模式。缓存可关闭或使用 Redis。
- 机器连接和项目配置分开管理。迁移先规划，再复制或重建、核验、切换。回退配置时保留源数据。
- [Compose 示例](../deploy/README.md)还包含 PostgreSQL 和 NATS。部署示例与当前项目实际选用的服务独立。

详见[服务命令和参数](MCP_DAILY_USE.md#可选的文件存储检索与缓存)、[文件来源和校验](08_ARTIFACT_PROVENANCE_CONTRACT.md)。
