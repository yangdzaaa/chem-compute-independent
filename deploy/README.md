# 可选开发服务

根目录的 [Compose 文件](../docker-compose.yml)定义 PostgreSQL、MinIO、Qdrant、NATS 和 Redis。可在仓库根目录用 `docker compose config --quiet` 检查配置，不启动容器。

PostgreSQL 容器使用[初始化脚本](postgres/init.sql)。该示例独立于当前 Mac 的日常任务库和测试库。执行本机集成回归时按[贡献指南](../CONTRIBUTING.md)选择测试入口。

项目后端按[服务说明](../docs/09_DATA_PLATFORM_CONTRACT.md)分别配置。部署前核对镜像版本、端口、持久卷、凭据来源与备份。示例环境值仅供开发。
