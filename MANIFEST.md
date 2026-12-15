# 仓库与发行文件

工作区当前跟踪文件用 `git ls-files` 查询。按[文档导航](docs/README.md)找到现行说明。工作区结构和发行内容分别核对。

- 开发包由 [uv workspace](pyproject.toml) 管理，包边界见[包职责](docs/04_PACKAGE_BOUNDARIES.md)。
- [便携安装器](tools/mcp/install_portable_mcp.py)选择程序、工作台资源、运行说明和技能。安装后的实际文件及哈希以该副本的 `install-manifest.json` 为准。
- 第三方代码与许可见[来源声明](THIRD_PARTY_NOTICES.md)和各组件许可文件。
