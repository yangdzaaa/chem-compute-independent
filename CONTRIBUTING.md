# 参与 Chem Compute 开发

[文档导航](docs/README.md) · [架构地图](docs/ARCHITECTURE_MAP.md) · [近期变更](CHANGELOG.md)

遇到使用问题，可先[提交可复现的故障或科学需求](https://github.com/yangdzaaa-afk/chem-compute-independent/issues/new/choose)。优先提供小型公开算例和预期结果，敏感问题按[安全说明](SECURITY.md)私下反馈。

开发前读[根目录工作约定](AGENTS.md)和涉及包的 `AGENTS.md`。科学功能扩展与日常故障修复均从可复现的用户操作出发。

## 复现与修改

1. 确认仓库根目录、当前提交与 `git status --short`，保留已有修改。记录失败操作、输入、预期结果和实际回执。
2. 从现有实现、测试和实际使用场景建立对照。按[科研经验调研与复用](docs/23_OPEN_SOURCE_REUSE_POLICY.md)核实方法或实践依据。明确哪项判断可能出错、哪一步成本最高、简化后仍须保留什么证据。查证入口见[外部参考](docs/19_EXTERNAL_REFERENCE_SOURCES.md)。
3. 优先复现问题，再改归属包。用同一输入验证正常、失败、证据不完整和下游使用。科学改动对照解析解、独立实现或可信样本，性能改动对照端到端开销及结果等价性。既有实现更合适时保留并补测。操作方式变化时更新[相应指南](docs/README.md)。

## 全仓排错与防回归

单人直接从上次未查项继续。把共享输入和依赖的操作放在一批，先说明实际问题、要保护的行为和验收方法。优先处理算错却显示成功、错用对象、丢数据、越权和重复执行。仅在用户明确要求多会话协作时使用[并行工作包](#并行工作包)。

1. **接续范围。** 对照当前版本和上次证据，按模块核对生产代码及变更、失败与跳过用例、覆盖缺口、用户报告和缺少实测的入口。沿[架构地图](docs/ARCHITECTURE_MAP.md)双向查找，从入口跟到最终读数，从可疑函数反查调用方。也要查没有 MCP 入口的解析器、后台进程、存储迁移、CLI、工作台和安装脚本。保留尚未审到的模块，不能用 Python 行覆盖代替其他语言或界面的检查。
2. **定位最早的错误。** 沿同一输入检查对象与版本、参数默认值、单位与数值、分支条件、写入与缓存、下游解释。对照原始数据或独立期望，查找错误被吞掉、缺失值变成零、部分成功被当成完成等情况。已覆盖的代码也可能缺少正确断言。找到共用根因后搜索同类实现和其他调用方，优先修归属层。
3. **修前修后用同一组对照。** 留下能暴露故障的最小反例和原本正确的邻近用例，修后两者都要满足各自的预期。为缺陷保留可重跑的回归断言。涉及状态时验证中断、重启和重试后的副作用，涉及科学量时说明比较依据、单位和误差容限。确需改变旧结果时，给出旧值、新值、依据和对历史缓存或下游结果的影响。
4. **实际使用。** 在已授权范围内优先用真实入口完成所需操作。本机可验的直接验，需要集群的按[远端开发验证默认协议](AGENTS.md#远端开发验证默认协议)在专用测试区验证。一次算例供多个环节复用，逐项核对实际走过的入口、文件身份、产物及下游读数。已有输出可验解析，不能替一次新提交作证。模拟用于故障注入等场景，预览、探测、实档回放和实算分别标明。缺环境或缺证的操作保留为待验，继续其他项。
5. **对照后交付。** 按下文选择验证范围。对同一操作比较修前修后的结果、成功路径、应拒绝的操作及副作用。逐项核对测试和静态诊断的增减，留意改名、跳过、删除和断言变弱。新增失败、错误放行、既有能力丢失或无法解释的数值变化，先修复复验，受影响范围不能标为通过。不得用其他新增通过项抵消。未改源码若依赖、输入、环境或调用方发生相关变化，也要复验。

每批沿用原交接，分开说清查过的代码和实际跑通的操作，列出本批修复、旧行为复验、还缺什么及下一步。保留上次通过的对照样本和依据。新结果只更新已复验的范围，不能用最近一次局部成功覆盖历史失败或未验项。

例如，验证优化后接静态计算时，让 POSCAR 和 CONTCAR 坐标不同。分别选两者，经过本地和远端赝势准备路径，核对实际暂存的晶胞、坐标与固定轴。再让选中结构在准备后发生变化，确认旧计划不会提交，原文件未被覆盖。只比较传输前后的摘要，发现不了一开始就选错结构的问题。

## MCP 与 Skill 同步验收

新增或改变 MCP 的可观察行为、方法、参数、判据、返回值或使用步骤时，以下五项一起验收。内部修复若保持公开契约和现有说明准确，复用现有协议示例并补缺陷回归即可。若实测与说明不一致，同批修正。

1. 从用户要完成的科研操作复现问题，修改实现并覆盖正常和异常路径。优先打通现有入口。涉及调用效率时，在相同输入和可比环境下对照从工具发现到结果使用的调用次数、耗时或回包大小。复用有效结果，按需展开明细和诊断，默认保留单位、参考态、关键限制及恢复线索。
2. 从本次源码启动 MCP，通过 `chem_compute_list_servers` 和 `chem_compute_list_tools` 核对实际注册、工具发现、完整参数定义和返回行为。检查默认值、单位和限制是否与实现一致。接口未变时复验原定义，无需重复注册。
3. 直接更新 `.codex/skills/` 下负责该操作的 Skill 或其已链接参考，写清适用目标、必要输入、最小调用、结果如何交给下一步。共用操作只写一处。参数细节由实时 schema 提供，示例不限定工具选择或执行顺序。
4. 写清科学适用范围、证据与单位、可得和不可得的结论、缺证与失败的处理方式。让 Agent 在已有授权内按实际状态自主推进至结果交付。操作结果不明先对账，避免重复提交。只有确需新授权或关键判断时才询问。
5. 在现有聚焦测试中用真实 MCP 协议执行新增或改动的示例。域工具经 `chem_compute_call_tool`，直接工具按发现结果调用。断言关键返回值、科学状态和下游使用，覆盖相关失败与恢复。使用隔离样本或授权预览，真实提交和科学资格须有各自证据。仅调用内部函数、查询 schema 或模拟成功不能替代示例实跑。

可直接把示例参数写在 Skill 的 `json mcp=工具名` 围栏中，用现有 [skill_example](packages/chem_compute_core/tests/_mcp_test_helpers.py) 读入。测试显式选择允许的操作，避免从文档自动执行任意命令。参见 [VASP 域调用](packages/chem_compute_core/tests/test_mcp_lightweight_reads.py) 和 [kMC 直接调用与续算](packages/chem_compute_core/tests/test_kmc_router.py)。复用现有测试夹具提供项目路径和动态回执，不复制完整 schema 或另建任务规范。

同一工具有多个示例时，保留真实工具名，用 `json mcp=工具名 case=示例名` 区分，在测试中传入对应的 `case`。示例名只供测试定位，调用时不传给 MCP。

入口保留意图选择、必要输入、关键限制和恢复步骤。把专项长例放在已有的 `references/`，从入口链接到对应章节。按工具名和 `case` 只读需要的示例。默认查找覆盖主入口与 `references/workflows.md`，其他文件显式传 `reference`。迁移时对照示例键、参数、来源和实际协议结果。安装验收在单次扫描内复用文档内容，独立安装目录分别校验，下次扫描重新读取。

## 并行工作包

仅用于用户明确要求的并行任务。总控先按实际科研操作检查基线，优先解决选错计算对象、错误放行、数据损坏和重复提交，再处理缺少成功调用的入口、高频故障和覆盖盲区。结合缺失行、调用关系和交接证据定范围。代码索引未找到测试时，再查动态路由、夹具和实际收集结果。

- **分配**　给出基线提交、具体失败输入或未覆盖函数、负责文件、共享接口负责人、上游样本、下游断言、可用环境和证据位置。把同一数据链上的正常、异常、恢复和性能对照一起交给负责人，预先列出受阻时可继续的工作。共享实现可直接交给合适的专业会话，总控承担跨组联验和未分配的关键缺口。
- **估算**　用同类会话上一批有效时间估算，目标每包 60–120 分钟。若一包约 15 分钟，下次合并约 4–8 个相关小项。按依赖和可用资源安排并发，预留联合测试容量。提前完成就继续包内任务，确已完成立即交接。小修无需单独唤醒全部会话。
- **交接**　简报默认 80 字以内，给出提交、修复前后结果、证据位置和剩余限制。详情留在原交接中，注明实算、实档回放、模拟、预览或阻断。总控检查同版本证据，只复验交叉影响、异常和关键链路。合并并确认无在途进程、未交接文件或未保存修改后，清理本批临时工作树和分支。

## 验证范围与覆盖率

**先连续修复，再集中验收。** 全仓遍历期间按当前问题选择用例，直接运行相关文件或测试节点。小修通过后继续下一项，复用同一输入、环境和有效回执。无需逐项收集全仓用例、汇总覆盖率、构建安装包或切换日常版本。涉及安装流程本身的修复须验证实际安装入口。

| 当前情况 | 本轮执行 | 何时扩大范围 |
| --- | --- | --- |
| 文档或工作约定 | 相对链接、命令、路径及差异检查 | 改动 Skill 调用示例时走真实 MCP |
| 局部缺陷 | 用失败样本复现，修后重放，加入正常对照、直接调用方与边界用例 | 变更穿过包边界或无法确定影响时扩大回归 |
| 公共路由、存储、调度授权、科学算法或默认值 | 检查各受影响入口、上下游、负例及恢复。科学量对照独立依据 | 在整合候选上运行受影响包的相关套件。影响遍及全包或无法界定时跑整包，跨包风险无法界定时跑全仓 |
| 一批实质改动完成并进入全仓验收、用户明确要求全量测试，或跨包风险无法界定 | 先固定候选提交，核对依赖、隔离目录和服务，再收集并执行一次全仓测试。单人自行执行，多会话由总控统一安排一人执行 | 按失败原因和修复影响决定重跑，用户指定最终版本全量时按指定版本执行 |

各包统一使用上表，保留专项必测项和原有断言。涉及包、公共入口或仓库契约时统一运行 `tools/verify_repo_contracts.py`。同一版本、配置和环境中已覆盖的用例不重复执行，记录实际执行版本和跳过项。全仓长测期间保持受测源码和测试不变，利用等待时间推进不影响该版本的独立工作。需要发布时集中安装和复验。

多个会话共用机器时，按整机预算分配 pytest 进程、数学库线程和服务。各工作树隔离临时目录、测试缓存、覆盖数据和项目状态，不能隔离的服务测试串行执行。远端 CI 确认实际步骤与运行记录。任务在分配运行器前失败时保留原状态、核对可得诊断，按同一提交在本机验收，分开报告两处结果。

**处理失败。** 先按共同错误归类，保留首个可复现样本及原日志。收集失败先修导入与环境，批量失败先查共享接口和测试替身。仅并发失败时保留工作进程、顺序与调用记录，复现相关组合。修后先验失败集、受影响套件和下游。单跑转绿仍须解释原异常。发现共享初始化缺陷、原结果失效或影响范围扩大时重新全量验证。只做了局部复测就分别报告全仓版本和补测版本。

### 对照两次测试结果

已有同范围的 pytest JUnit XML 时，先按用例名和参数比较，再看总数。比如两轮各失败一项，可能是原来的错误已消失，另一个原本通过的用例却失败了。先核对两次实际测试选择、退出码和收集情况。聚焦补测只核对选中的用例，不把未选的全仓用例视为丢失。

<details>
<summary>本机只读对照示例，复用两份已有的 --junitxml 输出</summary>

将 `before` 和 `after` 分别设为基线和候选报告路径。以下命令按变化类型输出数量和首例，便于回到原报告定位。它不执行测试，也无法判断断言或科学结果是否正确。

```bash
"$HOME/Python/environments/main-py312/bin/python" -B - "${before:?}" "${after:?}" <<'PY'
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

def cases(path):
    rows = {}
    for case in ET.parse(path).iter("testcase"):
        key = (case.get("classname", ""), case.get("name"))
        if not key[1] or key in rows:
            raise SystemExit(f"请核对缺名或重名用例 {key!r}")
        rows[key] = next((tag for tag in ("error", "failure", "skipped")
                          if case.find(tag) is not None), "passed")
    if not rows:
        raise SystemExit(f"报告无用例 {path}")
    return rows

old, new = map(cases, sys.argv[1:])
changes = defaultdict(list)
for key in sorted(old.keys() | new.keys()):
    pair = old.get(key, "absent"), new.get(key, "absent")
    if pair[0] != pair[1] or pair[1] in {"failure", "error"}:
        changes[pair].append(key)
print("基线", len(old), "候选", len(new))
for pair, keys in sorted(changes.items()):
    print(*pair, len(keys), keys[0])
PY
```

</details>

### 覆盖率增量

1. 固定统计范围、配置和基线提交，优先用已有覆盖明细按文件、函数和未命中分支分组。结合真实故障选样。每项写明触发条件、可观察的错误和期望结果。入口只有阻断记录时，补合法输入的成功用例。退役入口验证替代链，缺环境单列。
2. 在执行相关用例时同步采集覆盖。每组保留源码版本、文件内容摘要、测试选择和独立分片。核实子进程是否纳入采集，逐片确认读取成功。合并按仓库相对路径和相同内容归并命中行，避免重复累计。路径相同但内容不同的文件在候选版重测。
3. 将本轮实测与仅历史命中分开。内容相同且配置可比的历史命中可用于累计统计，不能证明当前行为。比较修改过的文件时按差异对齐保留行，单列旧缺口补齐、原有命中丢失、新增或改写的漏行、删除及无法对齐的行。不得把删除行、缩小口径、跳过用例或放宽断言算成补测。
4. 同一套件不再命中目标缺口时，检查未进入的条件、数据依赖、子进程和版本。换用能触发该路径的样本或恢复场景。不可达或仅特定平台可达的路径给出依据，保留未验证范围。验收同时说明真实业务结果和剩余风险。

#### 源码 MCP 子进程的覆盖率

本机 CPython 3.12 做语句覆盖时，可在本轮独立的 coverage 配置文件 `[run]` 中设置 `core = sysmon`，用 `--cov-config` 指向它。保留相同的采集范围和子进程配置，核对同一输入的分片和命中行。并发、超时或资源测试失效时先用原断言不采集复验，再单独比对采集开销。分支覆盖或动态上下文需使用支持相应能力的采集器，不为提速取消断言或降低覆盖范围。

通过 `start_mcp_server` 或 `router_stdio_parameters` 测试时，客户端收到响应后可能立即强制退出子进程，常规退出钩子来不及保存数据。需要统计这类调用时，在原回归命令上启用下列选项。不要为补采数据再跑一遍全仓。目录应在仓外且每批独立，所有并行进程结束后再合并。

```bash
(
  set -e
  work=$(mktemp -d /tmp/cc.XXXXXXXX)
  printf '验证目录 %s\n' "$work"
  export TMPDIR="$work" CHEM_COMPUTE_EVIDENCE_ROOT="$work/evidence"
  export CHEM_COMPUTE_TEST_MCP_COVERAGE_DIR="$work/mcp" COVERAGE_FILE="$work/.coverage"
  mkdir "$CHEM_COMPUTE_EVIDENCE_ROOT" "$CHEM_COMPUTE_TEST_MCP_COVERAGE_DIR"
  ~/.local/bin/chem-compute-test -q -o cache_dir="$work/cache" \
    packages/chem_compute_core/tests/test_electronic_spectra.py::test_source_mcp_prepares_and_reuses_followups
  python="$HOME/Python/environments/main-py312/bin/python"
  "$python" -m coverage combine --keep "$CHEM_COMPUTE_TEST_MCP_COVERAGE_DIR"
  "$python" -m coverage report --include='*/servers/electronic_post.py'
)
```

每个源码服务进程在工具处理函数返回时保存一份累计分片。若子进程已启用覆盖采集，沿用其路径过滤规则。合并时保持 `COVERAGE_FILE` 的文件名为 `.coverage`，目录可以不同。已有同版本的父进程数据时加 `--append`。此选项不改变安装版启动器、普通测试或强制退出方式。无工具调用、响应前崩溃和外部求解器内部执行均不能据此认定已验证。采集会增加耗时，性能对照应关闭采集。

#### 本机聚焦测试

以下本机示例用本地命令替身检查 Slurm 批量读取，输出单个模块的缺失行。它不接触集群，也不代表全仓覆盖率。需要定位单个失败时，可将测试文件替换为对应的 pytest 节点。

```bash
(
  set -e
  work=$(mktemp -d /tmp/cc.XXXXXXXX)
  printf '验证目录 %s\n' "$work"
  export TMPDIR="$work" COVERAGE_FILE="$work/.coverage"
  export CHEM_COMPUTE_EVIDENCE_ROOT="$work/evidence"
  mkdir "$CHEM_COMPUTE_EVIDENCE_ROOT"
  ~/.local/bin/chem-compute-test packages/chem_compute_core/tests/test_slurm_batched_reads.py \
    -q --tb=short -o cache_dir="$work/cache" --junitxml="$work/tests.xml" \
    --cov=packages/chem_compute_ops/src/chem_compute_ops --cov-report=
  "$HOME/Python/environments/main-py312/bin/python" -m coverage report -m \
    --include='*/chem_compute_ops/remote_slurm_monitor.py'
)
```

运行失败时先查看终端和验证目录内的 `tests.xml`。保留需交接的证据后，仅清理该次命令创建的目录。

## 本机验证

使用仓库外的 Python 3.12 环境。以下以日常项目流程为例，按实际改动替换测试路径。

```bash
PY="$HOME/Python/environments/main-py312/bin/python"
CHEM_COMPUTE_TEST_PYTHON="$PY" "$PY" tools/run_focused_tests.py packages/chem_compute_core/tests/test_project_execution_flow.py
```

- PostgreSQL 集成回归使用 `~/.local/bin/chem-compute-test <测试路径>`，连接专用测试库。
- 全仓验证先复用已核实的本机配置。把运行测试的 Python 所在 `bin` 目录加入本次进程的 `PATH`，用 `command -v packmol` 核查原生入口。单独指定测试解释器不会改变子进程的程序搜索路径。
- Multiwfn 原生验收同时核对 `CHEM_COMPUTE_MULTIWFN_EXECUTABLE` 和实际 `settings.ini`。配置在程序目录之外时，给测试进程显式传入区分大小写的 `Multiwfnpath`。SISSO++ 用 `CHEM_COMPUTE_SISSOPP_EXECUTABLE` 和安装时独立保存的 `CHEM_COMPUTE_SISSOPP_SHA256`。缺项时按用例补验，保留全仓原始结果和复验版本，勿把缺配置误记为平台限制。
- 本机各工作树复用 `main-py312` 的 pytest 和 pytest-xdist，无需在项目内安装副本。多文件回归可用 `~/.local/bin/chem-compute-test <测试路径> -n 4 --dist loadfile`，按本机负载调整进程数。对共享资源敏感的用例单独串行复验。
- 对改动的 Python 文件运行 `"$PY" -m ruff check <文件路径>`。涉及包边界或仓库契约时运行 `"$PY" tools/verify_repo_contracts.py`，同时遵循包级验证要求。
- 仅改文档时核对本地链接、示例路径和 `git diff --check`。改动 Skill 调用示例仍须通过 MCP 实跑。核对新文件时也检查暂存区差异。
- 需要真实计算时，每项操作先用匹配的 Chem Compute MCP 工具。按[日常计算流程](docs/MCP_USAGE.md)和当前授权执行，证据写入仓库外的 `CHEM_COMPUTE_EVIDENCE_ROOT`。

## 交付

审阅差异，只提交本次修改。并行任务使用独立工作区和分支，先分别验证，再在隔离工作区联合验收。按用户授权合并和推送。需要交付运行版本时，按[安装说明](docs/MCP_PORTABLE_INSTALL.md)同步版本并执行 `verify`。普通副本使用安装器的 `--overwrite`，manager/release 布局走对应升级流程。保留现有 MCP 配置，单独核对会话实际加载的版本。

用中文报告用户可见结果、验证范围、剩余限制和提交状态。影响方法或流程的选择要能从测试、方法配置、提交或交接中追溯到关键出处、适用版本和实测取舍。并行开发时由各组在原会话或提交中保留细节，主会话复核关键来源和跨模块对照，简报无需重复全文。
